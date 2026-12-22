"""Mathematically specified objectives used by the single shared trainer."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def lesson_batch_loss(logits: torch.Tensor, targets: torch.Tensor,
                      phase_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Use ordinary CE for documents and equal six-phase CE for reasoning rows."""
    if phase_ids is None:
        return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=0)
    if phase_ids.shape != targets.shape:
        raise ValueError("phase-label tensor must match target tensor")
    per_row = []
    for row in range(targets.shape[0]):
        supervised = targets[row] != 0
        labels = phase_ids[row]
        if bool((labels >= 0).any()):
            phase_losses = []
            for phase in range(6):
                mask = (labels == phase) & supervised
                if not bool(mask.any()):
                    raise ValueError(f"reasoning row {row} has no supervised targets for phase {phase}")
                phase_losses.append(F.cross_entropy(logits[row, mask].float(), targets[row, mask]))
            per_row.append(torch.stack(phase_losses).mean())
        else:
            if not bool(supervised.any()):
                raise ValueError(f"ordinary replay row {row} has no supervised targets")
            per_row.append(F.cross_entropy(logits[row, supervised].float(), targets[row, supervised]))
    return torch.stack(per_row).mean()

