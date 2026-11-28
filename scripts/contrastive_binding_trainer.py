"""Opt-in research trainer: margin-ranked answer sequence under competing facts.

Adds an explicit pairwise margin between the correct and inverted answer sequences on
the SAME passage. This is a margin-enhanced answer loss, not direct supervision of an
internal subject-to-chain representation. No new parameters, no architecture or
tokenizer change; the existing tied output head is used. Research only.
"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from mentra.artifacts.language import restore_model, weights_digest
from mentra.data.documents import answer_windows, sample_row_indices
from mentra.tokenization.bpe import ByteBPE

import auxiliary_binding_trainer as trainer

MARGIN = 1.0
CONTEXT_LENGTH = 128  # binding passages are 83-114 tokens; a 64-token window drops premises


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flip_answer(text: str) -> str:
    """Return the same passage/question with the yes/no answer inverted."""
    lines = text.splitlines()
    if not lines:
        raise ValueError('empty contrastive source')
    last = lines[-1].strip()
    if last.startswith('yes'):
        flipped = 'no.'
    elif last.startswith('no'):
        flipped = 'yes.'
    else:
        raise ValueError('contrastive source does not end in a yes/no answer')
    return '\n'.join(lines[:-1]) + '\n' + flipped


def contrastive_windows(records: list[dict], tokenizer: ByteBPE,
                        random_labels: bool = False):
    """Matched (preferred, disfavoured) answer windows for binding rows.

    Preferred is the true answer for the correct arm; in the control arm a fixed
    coin flip decides which of the two answers is treated as preferred, independently
    of the true relation.
    """
    source = [r for r in records
              if r['split'] == 'train' and r['family'].startswith('binding:')]
    if not source:
        raise ValueError('no binding rows available for contrastive windows')
    rng = random.Random(20261128)
    preferred, disfavoured = [], []
    for row in source:
        text = row['text']
        inverted = flip_answer(text)
        if random_labels and rng.random() < 0.5:
            good, bad = inverted, text
        else:
            good, bad = text, inverted
        for bucket, content, tag in ((preferred, good, 'preferred'),
                                     (disfavoured, bad, 'disfavoured')):
            item = dict(row)
            item['id'] = f"{row['id']}-{tag}"
            item['text'] = content
            item['sha256'] = hashlib.sha256(content.encode()).hexdigest()
            item['answer_prefix'] = ''
            bucket.append(item)
    good_data = answer_windows(preferred, tokenizer, CONTEXT_LENGTH, split='train',
                               answer_prefix='')
    bad_data = answer_windows(disfavoured, tokenizer, CONTEXT_LENGTH, split='train',
                              answer_prefix='')
    return good_data, bad_data


def verify_premises(records: list[dict], tokenizer: ByteBPE,
                    length: int = CONTEXT_LENGTH) -> None:
    """Fail closed if any window would discard a subject, fact or question."""
    binding = [row for row in records
               if row['split'] == 'train' and row['family'].startswith('binding:')]
    if not binding:
        raise ValueError('no binding rows to verify')
    data = answer_windows(binding, tokenizer, length, split='train', answer_prefix='')
    for index, row in enumerate(binding):
        if len([1, *tokenizer.encode(row['text'])]) + 1 > length:
            raise ValueError(f'binding row exceeds {length}-token context: {row["id"]}')
        decoded = tokenizer.decode([int(v) for v in data.inputs[index] if v != 0])
        if row['text'].splitlines()[0] not in decoded:
            raise ValueError(f'binding premises lost to truncation: {row["id"]}')


def _answer_ce(model, data, rows: torch.Tensor) -> torch.Tensor:
    """Per-example masked answer CE summed over supervised tokens."""
    logits, _ = model(data.inputs[rows], data.targets[rows])
    per_token = F.cross_entropy(logits.flatten(0, 1), data.targets[rows].flatten(),
                                ignore_index=0, reduction='none')
    return per_token.view(len(rows), -1).sum(1)


def contrastive_loss(model, preferred, disfavoured, rows: torch.Tensor) -> torch.Tensor:
    """Rank the preferred answer above the competing answer on the same passage."""
    good = _answer_ce(model, preferred, rows)
    bad = _answer_ce(model, disfavoured, rows)
    return F.softplus(good - bad + MARGIN).mean()


def train_contrastive(records, tokenizer: ByteBPE, parent_state: dict, out: Path, *,
                      seed: int, steps: int = 300, lam: float = 0.5,
                      random_labels: bool = False):
    model = restore_model(parent_state)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, betas=(.9, .95), eps=1e-8,
                            weight_decay=.1)
    gen = torch.Generator().manual_seed(seed)
    train_records = [r for r in records if r['split'] == 'train']
    verify_premises(records, tokenizer)
    main_data = answer_windows(train_records, tokenizer, CONTEXT_LENGTH, split='train')
    preferred, disfavoured = contrastive_windows(records, tokenizer, random_labels)
    if preferred.inputs.shape[0] != disfavoured.inputs.shape[0]:
        raise ValueError('contrastive pair sets are not aligned')
    for _step in range(1, steps + 1):
        main_rows = sample_row_indices(main_data, 8, gen)
        pair_rows = sample_row_indices(preferred, min(4, len(preferred.inputs)), gen)
        opt.zero_grad(set_to_none=True)
        _, main_loss = model(main_data.inputs[main_rows], main_data.targets[main_rows])
        ranking = contrastive_loss(model, preferred, disfavoured, pair_rows)
        loss = main_loss + lam * ranking
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    out.mkdir(parents=True, exist_ok=True)
    final_weights = weights_digest(model)
    provenance = {
        'schema': 'contrastive-candidate-provenance-v1',
        'seed': seed,
        'arm': 'control' if random_labels else 'correct',
        'parent_ledger_sha256': trainer.file_sha256(trainer.LEDGER),
        'training_records_sha256': trainer.records_sha256(records),
        'trainer_sha256': file_sha256(Path(__file__)),
        'tokenizer_sha256': tokenizer.sha256,
        'steps': steps,
        'lam': lam,
        'margin': MARGIN,
        'learning_rate': 1.5e-4,
        'batch_size': 8,
        'clip_norm': 1.0,
        'weights_sha256': final_weights,
    }
    torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                'step': steps, 'weights_sha256': final_weights,
                'provenance': provenance}, out / 'state.pt')
    return model, preferred.inputs.shape[0]
