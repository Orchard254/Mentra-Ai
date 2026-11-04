"""Deterministic evaluation on held-out bytes with fixed context windows."""

import torch
from torch.nn import functional as F


def evaluate_bytes(model, data: torch.Tensor, windows: int = 64, batch_size: int = 16) -> dict:
    """Return next-byte cross entropy and argmax accuracy on fixed windows.

    Fixed evenly spaced windows make repeated evaluations directly comparable.
    These are not independent samples, so reported accuracy isn't a confidence
    interval. The test split should be evaluated only after model selection.
    """
    block = model.cfg.context_size
    if len(data) <= block:
        raise ValueError("evaluation split is shorter than context size + 1")
    if windows < 1 or batch_size < 1:
        raise ValueError("windows and batch_size must be positive")
    starts = torch.linspace(0, len(data) - block - 1, steps=windows).round().long()
    was_training = model.training
    model.eval()
    total_nll = 0.0
    correct = 0
    count = 0
    try:
        with torch.no_grad():
            for p in range(0, windows, batch_size):
                subset = starts[p:p + batch_size].tolist()
                x = torch.stack([data[i:i + block] for i in subset]).to(next(model.parameters()).device)
                y = torch.stack([data[i + 1:i + block + 1] for i in subset]).to(x.device)
                logits, _ = model(x)
                total_nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()
                correct += (logits.argmax(dim=-1) == y).sum().item()
                count += y.numel()
    finally:
        model.train(was_training)
    return {"loss": round(total_nll / count, 5), "next_byte_accuracy": round(correct / count, 5), "evaluated_tokens": count}
