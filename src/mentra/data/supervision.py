"""Explicit native answer-span masks for verified project-authored TRAIN pairs."""
from __future__ import annotations

import torch

from ..tokenization.bpe import digest
from .documents import Windows, validate_documents


def supervised_windows(records: list[dict], tokenizer, length: int) -> Windows:
    """Shift once; mask all teacher/question/error tokens. Only answer+EOS have loss."""
    validate_documents(records)
    inputs, targets, identities = [], [], []
    for r in records:
        if r['split'] != 'train' or r['text'] != r['response_prompt'] + ' ' + r['response_target']:
            raise ValueError('supervision must match verified TRAIN document exactly')
        prefix = [1, *tokenizer.encode(r['response_prompt'])]
        response = [*tokenizer.encode(' ' + r['response_target']), 2]
        ids = prefix + response
        if len(ids) - 1 > length:
            raise ValueError('supervised context exceeds preregistered length; never silently truncate')
        x = ids[:-1]; y = [0] * (len(prefix) - 1) + response
        inputs.append(x + [0] * (length - len(x))); targets.append(y + [0] * (length - len(y)))
        identities.append(r['id'])
    return Windows(torch.tensor(inputs), torch.tensor(targets), tuple(identities), digest(records))
