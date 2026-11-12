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
@torch.no_grad()
def _decode_answer(model: MentraLM, question: str, *, max_answer_bytes: int = 24) -> tuple[str, bool]:
    """Return raw greedy answer and termination status; never consult the answer key."""
    from ..tokenization.byte import ByteTokenizer

    if max_answer_bytes < 1:
        raise ValueError("maximum answer length must be positive")
    prefix = f"Exercise: {question}\nAnswer: "
    tok = ByteTokenizer()
    ids = tok.encode(prefix)
    if not 1 <= len(ids) < model.cfg.context_size:
        raise ValueError("exercise question does not fit model context")
    device = next(model.parameters()).device
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    generated: list[int] = []
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_answer_bytes):
            logits, _ = model(tokens[:, -model.cfg.context_size:])
            value = int(logits[0, -1].argmax().item())
            if value == 10:
                return tok.decode(generated).strip(" \t\r"), True
            generated.append(value)
            tokens = torch.cat((tokens, torch.tensor([[value]], device=device)), dim=1)
    finally:
        model.train(was_training)
    return tok.decode(generated), False


@torch.no_grad()
def answer_exercise(model: MentraLM, question: str, *, max_answer_bytes: int = 24) -> str:
    """Same native greedy scoring as before: incomplete generations are incorrect."""
    answer, terminated = _decode_answer(model, question, max_answer_bytes=max_answer_bytes)
    return answer if terminated else ""


@torch.no_grad()
def probe_public_exercises(model: MentraLM, exercises: tuple, *, max_answer_bytes: int = 24,
                           limit: int = 0) -> dict:
    """Read-only development trace, NEVER a sealed exam or promotion decision."""
    from collections import Counter

    if not exercises or any(ex.split not in {"train", "validation", "diagnostic"} for ex in exercises):
        raise ValueError("probe accepts only nonempty public Academy exercise splits")
    if limit < 0:
        raise ValueError("probe limit must be nonnegative")
    subset = exercises[:limit] if limit else exercises
    records: list[dict] = []
    answers: Counter[str] = Counter()
    correct = 0
    for ex in subset:
        response, terminated = _decode_answer(model, ex.prompt, max_answer_bytes=max_answer_bytes)
        matched = terminated and response == ex.expected_answer
        correct += int(matched)
        answers[response if terminated else "<unterminated>"] += 1
        records.append({
            "id": ex.id, "split": ex.split, "family": ex.skill_family,
            "phase": ex.phase, "question": ex.prompt, "expected": ex.expected_answer,
            "actual": response, "terminated": terminated, "correct": matched,
        })
    return {
        "status": "read_only_public_development_probe_not_sealed",
        "sampled": len(records), "correct": correct,
        "accuracy": correct / len(records),
        "unique_responses": len(answers), "response_counts": dict(answers.most_common()),
        "records": records,
    }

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
