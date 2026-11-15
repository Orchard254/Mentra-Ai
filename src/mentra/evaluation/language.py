"""Token-weighted, read-only native V2 development metrics."""
from __future__ import annotations

import math

import torch

from ..data.documents import Windows
from ..modeling.language import LanguageModel


@torch.no_grad()
def next_token_metrics(model: LanguageModel, data: Windows) -> dict:
    total_loss, count = 0.0, 0
    was_training = model.training
    model.eval()
    try:
        for x, y in zip(data.inputs, data.targets):
            _, loss = model(x[None], y[None])
            tokens = int((y != 0).sum())
            total_loss += float(loss) * tokens
            count += tokens
    finally:
        model.train(was_training)
    if not count:
        raise ValueError('no evaluation labels')
    loss = total_loss / count
    return {'loss': loss, 'perplexity': math.exp(min(loss, 80)), 'tokens': count,
            'source_sha256': data.source_sha256, 'scope': 'public development, not sealed qualification'}
