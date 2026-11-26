"""Opt-in research trainer: adds subject-position binding supervision to a bounded lesson.

research/AUXILIARY_BINDING_OBJECTIVE_PLAN.md. Does NOT modify mentra.training.language.train()
or LanguageOptions; default lessons remain byte-identical. No promotion.
"""
from __future__ import annotations
import json, math, random, re, time
from pathlib import Path

import torch
from torch import nn

from mentra.artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from mentra.data.documents import windows, answer_windows
from mentra.tokenization.bpe import ByteBPE
from mentra.inference.language import sample
from category_relation_lesson import detailed_exam, make_doc, TRAIN_NONCE, TRAIN_FORMS, build_category_rows
from three_hop_lesson import build_3hop_rows, TRAIN_THIRD
import novel_label_lesson as n

QRE = re.compile(r'Is (\w+) in the (\w+) group\?')
SFRE = re.compile(r'The \w+ (?:is in|belongs to|is a member of|falls into|is listed in|'
                  r'is placed in|is categorized in|is part of) the (\w+) group\.')


def aux_target(row: dict, tokenizer: ByteBPE, random_labels: bool):
    """(subject token span, correct superfamily string) from a binding row."""
    body = row['text'].splitlines()[0]
    m = QRE.search(body)
    if not m:
        return None
    subject, queried = m.group(1), m.group(2)
    facts = SFRE.findall(body)
    if len(facts) < 2:
        return None
    # first fact belongs to first-mentioned subject, second to second; use the passage order
    subjects = re.findall(r'(\w+) is a young', body)
    if len(subjects) < 2:
        return None
    idx = subjects.index(subject) if subject in subjects else 0
    sf = facts[idx]
    if random_labels:
        sf = facts[(idx + 1) % len(facts)]
    sub_ids = tokenizer.encode(subject)
    return sub_ids, tokenizer.encode(sf), subject


def train_auxiliary(records, tokenizer: ByteBPE, parent_state: dict, out: Path, *,
                    seed: int, steps: int = 900, lam: float = 0.5, random_labels: bool = False):
    model = restore_model(parent_state)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, betas=(.9, .95), eps=1e-8, weight_decay=.1)
    gen = torch.Generator().manual_seed(seed)
    data = answer_windows(records, tokenizer, 64, split='train')
    by_id = {}
    for r in records:
        v = aux_target(r, tokenizer, random_labels)
        if v:
            by_id[r['id']] = v
    for step in range(1, steps + 1):
        x, y = sample_rows(data, 8, gen)
        opt.zero_grad(set_to_none=True)
        _, main_loss = model(x, y)
        # auxiliary CE: predict the subject's own superfamily from the query-subject position
        aux_terms = []
        for i in range(x.shape[0]):
            hit = by_id.get(data.document_ids[int(torch.randint(len(data.inputs), (1,), generator=gen))])
            # use the row whose input actually appears in the batch (IDs align with inputs)
            for j, ident in enumerate(data.document_ids):
                if torch.equal(x[i], data.inputs[j]):
                    hit = by_id.get(ident); break
            if not hit:
                continue
            sub_ids, target_ids, _ = hit
            pos = _find_subject_pos(x[i], sub_ids)
            if pos is None:
                continue
            logits = model(x[i:i+1])[0][0, pos]
            tgt = torch.tensor(target_ids, dtype=torch.long)
            aux_terms.append(nn.functional.cross_entropy(
                logits[torch.arange(len(tgt)) + 1].unsqueeze(0), tgt.unsqueeze(0)))
        aux = torch.stack(aux_terms).mean() if aux_terms else torch.zeros((), device=x.device)
        loss = main_loss + lam * aux
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'step': steps},
               out / 'state.pt')
    return model


def _sample_windows(data, n, rng):
    idx = [rng.randrange(len(data.inputs)) for _ in range(n)]
    return (torch.stack([torch.tensor(data.inputs[i]) for i in idx]),
            torch.stack([torch.tensor(data.targets[i]) for i in idx]))


def _find_subject_pos(row_ids, sub_ids):
    for i in range(len(row_ids) - len(sub_ids) + 1):
        if list(row_ids[i:i+len(sub_ids)]) == sub_ids:
            return i + len(sub_ids) - 1
    return None
