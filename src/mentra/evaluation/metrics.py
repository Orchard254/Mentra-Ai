"""Independent, read-only evaluation of native Mentra model windows."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from ..modeling.transformer import MentraLM

# Two-sided normal quantiles for the confidence levels the project uses.
_NORMAL_QUANTILES = {0.90: 1.6448536269514722, 0.95: 1.959963984540054,
                     0.99: 2.5758293035489004}


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple:
    """Wilson score interval for a binomial proportion.

    A normal approximation is wrong exactly where an examination is decided:
    near 1.0 with a few hundred items. The Wilson interval stays inside the
    unit interval and keeps a sensible width at 0 and 1.
    """
    if total < 0 or successes < 0 or successes > total:
        raise ValueError('invalid binomial counts')
    if confidence not in _NORMAL_QUANTILES:
        raise ValueError(f'unsupported confidence level: {confidence}')
    if total == 0:
        return (0.0, 1.0)
    z = _NORMAL_QUANTILES[confidence]
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    spread = (z / denominator) * math.sqrt(proportion * (1 - proportion) / total
                                          + z * z / (4 * total * total))
    return (max(0.0, centre - spread), min(1.0, centre + spread))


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
@torch.no_grad()
def answer_exercise(model: MentraLM, question: str, *, max_answer_bytes: int = 24) -> str:
    """Greedy, newline-terminated native student answer; no teacher or key in prompt."""
    from ..tokenization.byte import ByteTokenizer

    if max_answer_bytes < 1:
        raise ValueError("maximum answer length must be positive")
    prefix = f"Exercise: {question}\nAnswer: "
    tokenizer = ByteTokenizer()
    prefix_ids = tokenizer.encode(prefix)
    if not prefix_ids or len(prefix_ids) >= model.cfg.context_size:
        raise ValueError("exercise question does not fit model context")
    device = next(model.parameters()).device
    tokens = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    generated: list[int] = []
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_answer_bytes):
            logits, _ = model(tokens[:, -model.cfg.context_size:])
            value = int(logits[0, -1].argmax().item())
            if value == 10:
                return tokenizer.decode(generated).strip(" \t\r")
            generated.append(value)
            tokens = torch.cat((tokens, torch.tensor([[value]], device=device)), dim=1)
    finally:
        model.train(was_training)
    # No terminator: the answer might be an accidental truncation, so mark wrong.
    return ""


@torch.no_grad()
def evaluate_exercises(model: MentraLM, exercises: tuple, *, max_answer_bytes: int = 24) -> dict:
    """Public development exercise checks; never certifies a sealed exam or graduation."""
    if not exercises or any(x.split not in {"diagnostic", "validation"} for x in exercises):
        raise ValueError("development scoring accepts only diagnostic or validation exercises")
    stats: dict[str, dict[str, int]] = {}
    wrong: list[str] = []
    was_training = model.training
    try:
        for ex in exercises:
            response = answer_exercise(model, ex.prompt, max_answer_bytes=max_answer_bytes)
            result = stats.setdefault(ex.skill_family, {"correct": 0, "total": 0})
            result["total"] += 1
            # Case conversion and case identification are case-sensitive by contract.
            if response == ex.expected_answer:
                result["correct"] += 1
            else:
                wrong.append(ex.id)
    finally:
        model.train(was_training)
    total = sum(x["total"] for x in stats.values())
    correct = sum(x["correct"] for x in stats.values())
    return {
        "status": "development_exercises_not_sealed_or_graduation",
        "total": total,
        "correct": correct,
        "accuracy": correct / total,
        "per_family": {name: {**counts, "accuracy": counts["correct"] / counts["total"]}
                       for name, counts in sorted(stats.items())},
        "failed_ids": wrong,
    }
