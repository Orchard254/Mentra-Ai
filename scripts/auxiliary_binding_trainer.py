"""Opt-in research trainer: masked subject-to-chain sequence supervision.

The canonical next-token lesson is unchanged. For each binding row, an auxiliary
example is built from the passage plus a direct subject prompt; only the subject's
own superfamily sequence is supervised. This teaches retrieval of the
subject-to-chain relationship, not prediction of arbitrary question positions.
Research-only; no promotion.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from mentra.artifacts.language import restore_model, weights_digest
from mentra.data.documents import answer_windows, sample_row_indices
from mentra.tokenization.bpe import ByteBPE

QRE = re.compile(r'Is (\w+) in the (\w+) group\?')
SFRE = re.compile(
    r'The \w+ (?:is in|belongs to|is a member of|falls into|is listed in|'
    r'is placed in|is categorized in|is part of) the (\w+) group\.')


@dataclass(frozen=True)
class AuxTarget:
    subject: str
    superfamily: str
    subject_ids: tuple[int, ...]
    superfamily_ids: tuple[int, ...]
    question: str


def aux_target(row: dict, tokenizer: ByteBPE, random_labels: bool = False) -> AuxTarget | None:
    """Resolve the queried subject to its own chain's superfamily."""
    body = row['text'].splitlines()[0]
    match = QRE.search(body)
    if not match:
        return None
    subject, asked = match.groups()
    families = SFRE.findall(body)
    subjects = re.findall(r'(\w+) is a young \w+\.', body)
    if len(families) != 2 or len(subjects) != 2 or subject not in subjects:
        return None
    family = families[1 - subjects.index(subject)] if random_labels else families[subjects.index(subject)]
    return AuxTarget(
        subject=subject,
        superfamily=family,
        subject_ids=tuple(tokenizer.encode(subject)),
        superfamily_ids=tuple(tokenizer.encode(family)),
        question=f'Is {subject} in the {asked} group?',
    )


def make_auxiliary_records(records: list[dict], tokenizer: ByteBPE,
                           random_labels: bool = False) -> list[dict]:
    """Build masked retrieval examples: passage + subject cue -> superfamily."""
    aux_records = []
    for row in records:
        target = aux_target(row, tokenizer, random_labels)
        if target is None:
            continue
        body = row['text'].splitlines()[0]
        passage = body.rsplit('Is ', 1)[0]
        number = re.search(r'(\d+)$', row['id'])
        item = number.group(1) if number else '0'
        text = f'Example {item}: {passage}\nSubject: {target.subject}\nChain: {target.superfamily}'
        family = f"{row['family']}:aux-chain"
        aux_records.append({
            'id': f"{row['id']}-aux-chain",
            'text': text,
            'license': row.get('license', 'owner-authorized'),
            'consent': row.get('consent', 'Owner-authorized original deterministic exercises 2026-11-26.'),
            'provenance': 'auxiliary-subject-chain-objective-v1',
            'sha256': hashlib.sha256(text.encode()).hexdigest(),
            'language': 'en',
            'stage': 'sentences',
            'split': row['split'],
            'family': family,
            'template_family': family,
            'version': '1.0.0',
            'storage_location': 'output/auxiliary-binding-3seed/auxiliary.jsonl',
            'approved': True,
            'answer_prefix': 'Chain:',
        })
    return aux_records


def build_auxiliary_windows(records: list[dict], tokenizer: ByteBPE,
                            random_labels: bool = False):
    """Masked answer windows plus source-row -> target token IDs."""
    aux_records = make_auxiliary_records(records, tokenizer, random_labels)
    data = answer_windows(aux_records, tokenizer, 128, split='train', answer_prefix='Chain:')
    targets = {}
    for source, row_id in enumerate(data.document_ids):
        original = row_id.removesuffix('-aux-chain')
        row = next(r for r in records if r['id'] == original)
        target = aux_target(row, tokenizer, random_labels)
        if target is not None:
            targets[source] = target.superfamily_ids
    return data, targets


def auxiliary_loss(model, data, source_rows: torch.Tensor, targets: dict) -> torch.Tensor:
    """Ordinary masked next-token CE over the auxiliary superfamily answers."""
    x, y = data.inputs[source_rows], data.targets[source_rows]
    for i in range(y.shape[0]):
        source = int(source_rows[i])
        if source in targets:
            labels = [int(v) for v in y[i] if int(v) != 0]
            if labels[:-1] != list(targets[source]) or labels[-1] != 2:
                raise ValueError('auxiliary answer labels are not aligned with superfamily target')
    _, loss = model(x, y)
    return loss


def train_auxiliary(records, tokenizer: ByteBPE, parent_state: dict, out: Path, *,
                    seed: int, steps: int = 900, lam: float = 0.5,
                    random_labels: bool = False):
    model = restore_model(parent_state)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, betas=(.9, .95), eps=1e-8,
                            weight_decay=.1)
    gen = torch.Generator().manual_seed(seed)
    main_data = answer_windows(records, tokenizer, 64, split='train')
    aux_data, aux_targets = build_auxiliary_windows(records, tokenizer, random_labels)
    if not aux_targets:
        raise ValueError('no masked auxiliary targets')
    for step in range(1, steps + 1):
        main_rows = sample_row_indices(main_data, 8, gen)
        aux_rows = sample_row_indices(aux_data, min(4, len(aux_data.inputs)), gen)
        opt.zero_grad(set_to_none=True)
        _, main_loss = model(main_data.inputs[main_rows], main_data.targets[main_rows])
        aux = auxiliary_loss(model, aux_data, aux_rows, aux_targets)
        loss = main_loss + lam * aux
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                'step': steps, 'weights_sha256': weights_digest(model)}, out / 'state.pt')
    return model, aux_targets
