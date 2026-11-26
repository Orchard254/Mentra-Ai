"""Opt-in research trainer: subject-position binding supervision alongside next-token CE.

research/AUXILIARY_BINDING_OBJECTIVE_PLAN.md. Does NOT modify mentra.training.language.train()
or LanguageOptions; default lessons remain byte-identical. No promotion.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from mentra.artifacts.language import restore_model, weights_digest
from mentra.data.documents import answer_windows, sample_row_indices
from mentra.tokenization.bpe import ByteBPE

QRE = re.compile(r'Is (\w+) in the (\w+) group\?')
SFRE = re.compile(
    r'The \w+ (?:is in|belongs to|is a member of|falls into|is listed in|'
    r'is placed in|is categorized in|is part of) the (\w+) group\.')


@dataclass(frozen=True)
class AuxTarget:
    subject_ids: tuple[int, ...]
    superfamily_ids: tuple[int, ...]
    question: str
    subject_end_char: int


def query_subject_position(row_ids: torch.Tensor, tokenizer: ByteBPE,
                           target: AuxTarget) -> int | None:
    """Find the token containing the query subject's final character.

    BPE may merge the final subject character with the following whitespace, so a
    stand-alone subject-token subsequence is not a reliable alignment mechanism.
    The binding exercises are ASCII, making decoded character offsets exact here.
    """
    tokens = [int(token) for token in row_ids.tolist() if int(token) != 0]
    text = tokenizer.decode(tokens)
    question_start = text.rfind(target.question)
    if question_start < 0:
        return None
    required_end = question_start + target.subject_end_char
    seen = 0
    for pos, token in enumerate(tokens):
        seen += len(tokenizer.decode([token]))
        if seen >= required_end:
            return pos
    return None


def aux_target(row: dict, tokenizer: ByteBPE, random_labels: bool = False) -> AuxTarget | None:
    """Resolve the queried subject to ITS OWN chain's superfamily from the passage.

    The random-label control deliberately uses the other chain's superfamily.  The question
    span is retained so the auxiliary loss cannot accidentally supervise an earlier passage
    mention of the same subject.
    """
    body = row['text'].splitlines()[0]
    m = QRE.search(body)
    if not m:
        return None
    subject, asked_superfamily = m.groups()
    families = SFRE.findall(body)
    subjects = re.findall(r'(\w+) is a young \w+\.', body)
    if len(families) != 2 or len(subjects) != 2 or subject not in subjects:
        return None
    own_index = subjects.index(subject)
    family = families[1 - own_index] if random_labels else families[own_index]
    question = f'Is {subject} in the {asked_superfamily} group?'
    subject_ids = tuple(tokenizer.encode(subject))
    return AuxTarget(subject_ids, tuple(tokenizer.encode(family)), question,
                     len(f'Is {subject}'))


def build_aux_index(records, data, tokenizer: ByteBPE, random_labels: bool = False):
    """source row -> (query-subject final token position, superfamily token IDs)."""
    index = {}
    targets_by_id = {}
    for r in records:
        t = aux_target(r, tokenizer, random_labels)
        if t:
            targets_by_id[r['id']] = t
    for j, ident in enumerate(data.document_ids):
        target = targets_by_id.get(ident)
        if target is None:
            continue
        position = query_subject_position(data.inputs[j], tokenizer, target)
        if position is not None:
            index[j] = (position, target.superfamily_ids)
    return index


def auxiliary_loss(model, x: torch.Tensor, source_rows: torch.Tensor,
                   aux_index: dict) -> torch.Tensor:
    """Every query-superfamily target token is predicted from the query-subject position.

    This keeps the plan's subject-position frame constant while using ordinary
    vocabulary-shaped CE for each target token.
    """
    terms = []
    for i in range(x.shape[0]):
        source = int(source_rows[i])
        if source not in aux_index:
            continue
        pos, family_ids = aux_index[source]
        logits, _ = model(x[i:i + 1])
        query_logits = logits[0, pos]  # [vocab]
        targets = torch.tensor(family_ids, dtype=torch.long,
                               device=query_logits.device)
        # Every target token predicts from the same query-subject hidden state.
        repeated_query_logits = query_logits.unsqueeze(0).expand(len(targets), -1)
        terms.append(F.cross_entropy(repeated_query_logits, targets))
    if not terms:
        return torch.zeros((), device=x.device)
    return torch.stack(terms).mean()


def train_auxiliary(records, tokenizer: ByteBPE, parent_state: dict, out: Path, *,
                    seed: int, steps: int = 900, lam: float = 0.5,
                    random_labels: bool = False):
    model = restore_model(parent_state)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, betas=(.9, .95), eps=1e-8,
                            weight_decay=.1)
    gen = torch.Generator().manual_seed(seed)
    data = answer_windows(records, tokenizer, 64, split='train')
    aux_index = build_aux_index(records, data, tokenizer, random_labels)
    if not aux_index:
        raise ValueError('no aligned auxiliary targets in sampled windows')
    for step in range(1, steps + 1):
        source_rows = sample_row_indices(data, 8, gen)
        x, y = data.inputs[source_rows], data.targets[source_rows]
        opt.zero_grad(set_to_none=True)
        _, main_loss = model(x, y)
        aux = auxiliary_loss(model, x, source_rows, aux_index)
        loss = main_loss + lam * aux
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                'step': steps, 'weights_sha256': weights_digest(model)}, out / 'state.pt')
    return model, aux_index
