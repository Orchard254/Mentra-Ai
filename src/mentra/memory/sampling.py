"""Sampled-token accounting for memory training (research-only; no model/data writes).

Measures ACTUALLY sampled supervised answer + EOS tokens (label != PAD(0)); PAD is never counted.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from ..data.documents import Windows, sample_rows
from .compositional import REPLAY_CONDITION, REPLAY_FRACTION, assert_replay_integrity

EOS_TOKEN = 2  # end-of-turn marker supervised by answer_windows; PAD=0 is never supervised


@dataclass(frozen=True)
class SampledTokens:
    """Actually-sampled supervised tokens from produced tensors (answer + EOS; never padding)."""
    supervised: int   # answer + EOS tokens with label != PAD(0)
    answer: int       # supervised answer tokens (label != 0 and != EOS)
    eos: int          # supervised EOS tokens (label == EOS_TOKEN)
    rows: int         # whole rows actually sampled


@dataclass(frozen=True)
class TrainingAccounting:
    """Measured actual new/replay exposure vs nominal budgets (replay + new share one total)."""
    steps: int
    new_supervised: int
    new_answer: int
    new_eos: int
    new_rows: int
    replay_supervised: int
    replay_answer: int
    replay_eos: int
    replay_rows: int
    nominal_new_budget: int
    nominal_replay_budget: int
    nominal_total_budget: int

    @property
    def total_supervised(self) -> int:
        return self.new_supervised + self.replay_supervised

    @property
    def total_answer(self) -> int:
        return self.new_answer + self.replay_answer

    @property
    def total_eos(self) -> int:
        return self.new_eos + self.replay_eos

    @property
    def achieved_replay_fraction(self) -> float:
        total = self.total_supervised
        return self.replay_supervised / total if total else 0.0

    def as_dict(self) -> dict:
        return asdict(self) | {
            "total_supervised": self.total_supervised, "total_answer": self.total_answer, "total_eos": self.total_eos,
            "achieved_replay_fraction": self.achieved_replay_fraction,
        }


def add_tokens(a: SampledTokens, b: SampledTokens) -> SampledTokens:
    return SampledTokens(a.supervised + b.supervised, a.answer + b.answer, a.eos + b.eos, a.rows + b.rows)


def count_supervised(y: torch.Tensor) -> SampledTokens:
    """Count actually-sampled supervised tokens in a produced target tensor (answer vs EOS; never PAD)."""
    supervised = int((y != 0).sum())
    eos = int((y == EOS_TOKEN).sum())
    return SampledTokens(supervised, supervised - eos, eos, int(y.shape[0]))


def trim_last_row_answer(y: torch.Tensor, excess: int) -> torch.Tensor:
    """Remove `excess` trailing supervised ANSWER tokens on the last row; preserve EOS, PAD and prompt masks."""
    if excess <= 0:
        return y
    out = y.clone()
    row = out[-1].clone()
    supervised_idx = torch.nonzero(row != 0, as_tuple=False).flatten().tolist()
    answer_idx = supervised_idx[:-1]  # last supervised token is EOS; never remove it
    for pos in answer_idx[-excess:]:
        row[pos] = 0
    out[-1] = row
    return out


def sample_rows_exact(data: Windows, budget: int, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, SampledTokens]:
    """Whole-row sample + trim trailing answer tokens on last row to hit EXACTLY `budget` supervised tokens."""
    if budget < 1:
        raise ValueError("positive token budget required")
    rows_x, rows_y, total = [], [], 0
    while total < budget:
        sx, sy = sample_rows(data, 1, rng)
        rows_x.append(sx[0])
        rows_y.append(sy[0])
        total += int((sy != 0).sum())
    x = torch.stack(rows_x)
    y = trim_last_row_answer(torch.stack(rows_y), total - budget)
    return x, y, count_supervised(y)


def _replay_accounting(condition: str, accounting, *, train_examples,
                       replay_examples: list[str], eval_ids: list[str]) -> dict:
    """Replay accounting from MEASURED actual sampled supervised answer + EOS tokens (never nominal-only).

    replay + new share one total; ACHIEVED replay fraction reported; replay membership from
    training only, never eval; totals are comparable across conditions (see assert_comparable_totals).
    """
    total = int(accounting.total_supervised)
    new = int(accounting.new_supervised)
    replay = int(accounting.replay_supervised)
    if new + replay != total:
        raise ValueError("new + replay != total supervised tokens")
    if total != int(accounting.nominal_total_budget):
        raise ValueError(f"measured total {total} != nominal budget {accounting.nominal_total_budget}")
    is_replay = condition == REPLAY_CONDITION
    # replay membership integrity: replay from training only, never eval
    train_ids = [getattr(e, "example_id", e) for e in train_examples]
    assert_replay_integrity(replay_examples, train_ids + replay_examples, eval_ids)
    has_replay = bool(replay_examples)
    return {
        "condition": condition,
        "total_tokens": total, "new_skill_tokens": new, "replay_tokens": replay,
        "total_answer_tokens": int(accounting.total_answer), "total_eos_tokens": int(accounting.total_eos),
        "new_answer_tokens": int(accounting.new_answer), "new_eos_tokens": int(accounting.new_eos),
        "replay_answer_tokens": int(accounting.replay_answer), "replay_eos_tokens": int(accounting.replay_eos),
        "achieved_replay_fraction": replay / total if total else 0.0,
        "target_replay_fraction": REPLAY_FRACTION if (is_replay and has_replay) else 0.0,
        "nominal_total_budget": int(accounting.nominal_total_budget),
        "nominal_new_budget": int(accounting.nominal_new_budget), "nominal_replay_budget": int(accounting.nominal_replay_budget),
        "replay_condition": is_replay, "replay_examples": len(replay_examples),
        "replay_rows_sampled": int(accounting.replay_rows), "new_rows_sampled": int(accounting.new_rows),
        "measured_not_nominal": True,
    }


def assert_comparable_totals(accounts) -> None:
    """Enforce comparable total supervised budgets across conditions (all equal)."""
    totals = [int(a["total_tokens"]) for a in accounts]
    if not totals:
        raise ValueError("no accounting to compare")
    if any(t != totals[0] for t in totals):
        raise ValueError(f"comparable total budgets across conditions required; got {totals}")
