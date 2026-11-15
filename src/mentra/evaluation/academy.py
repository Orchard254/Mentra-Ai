"""Read-only neural task grading against authored heldout answers; no grammar engine."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch
from torch.nn import functional as F

from ..artifacts.language import weights_digest
from ..inference.language import sample


def load_probes(path: str | Path, expected_sha256: str) -> list[dict]:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('preregistered examination checksum mismatch')
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if not rows or len({r['id'] for r in rows}) != len(rows) or len({r['prompt'] for r in rows}) != len(rows):
        raise ValueError('missing/duplicate examination items')
    for row in rows:
        if row.get('split') != 'examination' or row['answer'] not in row['choices'] or len(set(row['choices'])) < 2:
            raise ValueError('invalid heldout task answer/choices')
    return rows


def assert_unseen(probes: list[dict], records: list[dict], tokenizer) -> None:
    texts = [' '.join(d['text'].casefold().split()) for d in records if d['split'] == 'train']
    # Fitting a vocabulary on a prompt would also undermine the unseen claim.
    pieces = [value.decode('utf-8', errors='ignore').casefold() for value in tokenizer.vocabulary[4:]]
    for probe in probes:
        prompt = ' '.join(probe['prompt'].casefold().split())
        if any(prompt in text for text in texts) or any(probe['prompt'].casefold() in part for part in pieces):
            raise ValueError('examination prompt appears in teaching or fitted vocabulary')


@torch.no_grad()
def completion_log_probability(model, tokenizer, prompt: str, answer: str) -> float:
    device = next(model.parameters()).device
    prefix = [1, *tokenizer.encode(prompt)]
    completion = tokenizer.encode(' ' + answer + '\n')
    prefix = prefix[-(model.cfg.context_size - len(completion) + 1):]
    ids = prefix + completion
    logits = model(torch.tensor([ids[:-1]], dtype=torch.long, device=device))[0][0]
    positions = torch.arange(len(prefix) - 1, len(ids) - 1, device=device)
    return float(F.log_softmax(logits[positions], dim=-1).gather(1, torch.tensor(completion, device=device)[:, None]).sum())


def first_answer(text: str) -> str:
    words = text.strip().split()
    return words[0].strip('"\'.,:;!?()[]').casefold() if words else ''


def evaluate_probes(model, tokenizer, probes: list[dict], probe_sha256: str,
                    *, max_new_tokens: int = 8) -> dict:
    was_training = model.training
    model.eval()
    items = []
    try:
        for probe in probes:
            output = sample(model, tokenizer, probe['prompt'], max_new_tokens=max_new_tokens, greedy=True)
            scores = {choice: completion_log_probability(model, tokenizer, probe['prompt'], choice)
                      for choice in probe['choices']}
            choice = max(scores, key=scores.get)
            items.append({**probe, 'output': output, 'first_answer': first_answer(output['continuation']),
                          'correct': first_answer(output['continuation']) == probe['answer'].casefold(),
                          'full_response_exact': output['continuation'].strip().casefold() == probe['answer'].casefold(),
                          'choice': choice, 'choice_correct': choice == probe['answer'], 'choice_log_probabilities': scores})
    finally:
        model.train(was_training)
    return {'probe_sha256': probe_sha256, 'items': items, 'count': len(items),
            'first_answer_accuracy': sum(row['correct'] for row in items) / len(items),
            'full_response_exact_accuracy': sum(row['full_response_exact'] for row in items) / len(items),
            'choice_accuracy': sum(row['choice_correct'] for row in items) / len(items),
            'choice_scoring': 'logP(space + authored candidate + newline | separately encoded prompt); no EOS',
            'scope': 'raw model outputs; first-answer scoring does not certify complete grammatical responses'}


def practice_report(model, tokenizer, corpus, identities: tuple[str, ...], stage: str) -> dict:
    items = []
    for row in corpus.practice(identities, stage):
        output = sample(model, tokenizer, row['prompt'], max_new_tokens=16)
        normalized = lambda value: re.sub(r'\s+', ' ', value).strip().casefold()
        items.append({**row, 'output': output, 'correct': normalized(output['continuation']) == normalized(row['answer']),
                      'grading_scope': 'exact authored reference only, not a general semantic error judgment'})
    return {'schema': 'mentra-academy-practice-v1', 'corpus_sha256': corpus.sha256, 'weights_sha256': weights_digest(model), 'split': 'train', 'items': items}
