"""Independent, read-only evaluation of native Mentra model windows."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ..modeling.transformer import MentraLM


@torch.no_grad()
def evaluate(model: MentraLM, data: torch.Tensor, *, windows: int = 8) -> dict:
    """Fixed validation windows do not consume training RNG state."""
    model.eval()
    context = model.cfg.context_size
    if len(data) <= context or windows < 1:
        raise ValueError("validation data too short or windows invalid")
    max_start = len(data) - context - 1
    starts = torch.linspace(0, max_start, steps=windows).long().unique().tolist()
    losses: list[float] = []
    correct = total = 0
    device = next(model.parameters()).device
    for start in starts:
        x = data[start:start + context].unsqueeze(0).to(device)
        y = data[start + 1:start + context + 1].unsqueeze(0).to(device)
        logits, _ = model(x)
        losses.append(float(F.cross_entropy(logits.flatten(0, 1), y.flatten()).item()))
        correct += int((logits.argmax(dim=-1) == y).sum().item())
        total += y.numel()
    return {"loss": sum(losses) / len(losses), "next_byte_accuracy": correct / total,
            "evaluated_tokens": total, "windows": len(starts)}

