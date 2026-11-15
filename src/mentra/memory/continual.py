"""Selected verified prior exercises and independently measured forgetting."""
from __future__ import annotations

from ..data.lessons import Exercise, Lesson, check_leakage
from ..evaluation.exercises import assess


def replay_exercises(prior: tuple[Lesson, ...], current: Lesson) -> tuple[Exercise, ...]:
    """Deterministic, de-duplicated TRAIN memory; preserve all accepted skills."""
    check_leakage([e for lesson in (*prior, current) for e in lesson.exercises])
    selected, seen = [], set()
    for lesson in sorted(prior, key=lambda lesson: lesson.manifest["id"]):
        for exercise in sorted(lesson.split("train"), key=lambda e: e.id):
            signature = (exercise.problem, exercise.answer, exercise.evaluator)
            if signature not in seen:
                selected.append(exercise); seen.add(signature)
    return tuple(selected)


def retention(student, prior: tuple[Lesson, ...]) -> dict:
    """Repeated public validation probes, NOT a repeatedly inspected sealed exam."""
    return {lesson.manifest["skill"]: {
        "dataset_sha256": lesson.sha256,
        **assess(student, lesson.split("validation"), limit=lesson.manifest["evaluation"]["max_new_tokens"])
    } for lesson in prior}


def retention_gate(before: dict, after: dict, *, minimum: float, max_drop: float) -> list[str]:
    reasons = []
    if before.keys() != after.keys():
        reasons.append("missing previous-skill retention coverage")
    for skill, old in before.items():
        new = after.get(skill, {})
        if (old.get("accuracy") is None or new.get("accuracy") is None or not old.get("count") or
            old.get("count") != new.get("count") or old.get("dataset_sha256") != new.get("dataset_sha256")):
            reasons.append(f"invalid retention evidence: {skill}")
        elif new["accuracy"] < minimum or old["accuracy"] - new["accuracy"] > max_drop:
            reasons.append(f"retention failed: {skill}")
    return reasons
