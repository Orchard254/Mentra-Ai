"""Trusted response grading is separate from native student inference."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation

from ..data.lessons import Exercise


def grade(exercise: Exercise, response: dict) -> bool:
    prediction = response["continuation"]
    if exercise.evaluator == "exact":
        return prediction == exercise.answer and response["terminated"]
    if exercise.evaluator == "casefold":
        return prediction.strip().casefold() == exercise.answer.strip().casefold() and response["terminated"]
    if exercise.evaluator == "numeric":
        try:
            value, target = Decimal(prediction.strip()), Decimal(exercise.answer.strip())
            return value.is_finite() and target.is_finite() and value == target and response["terminated"]
        except InvalidOperation:
            return False
    raise ValueError("unregistered exercise evaluator")


def assess(student, exercises: tuple[Exercise, ...], *, limit: int) -> dict:
    """Unassisted raw generations; evaluator labels never enter the prompt."""
    rows = []
    for exercise in exercises:
        response = student.respond(exercise.problem, limit=limit)
        rows.append({"id": exercise.id, "skill": exercise.skill, "family": exercise.family,
                     "template": exercise.template, "partition": exercise.partition,
                     "learning_target": exercise.strategy.target if exercise.strategy else "solution",
                     "strategy_id": exercise.strategy.id if exercise.strategy else None,
                     "response": response, "correct": grade(exercise, response)})
    return aggregate(rows)


def aggregate(rows: list[dict]) -> dict:
    groups = {}
    templates = {}
    targets = {}
    strategies = {}
    for row in rows:
        groups.setdefault(row["family"], []).append(row["correct"])
        templates.setdefault(row.get("template", row["family"]), []).append(row["correct"])
        targets.setdefault(row.get("learning_target", "solution"), []).append(row["correct"])
        if row.get("strategy_id"):
            strategies.setdefault(row["strategy_id"], []).append(row["correct"])
    return {"count": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows) if rows else None,
            "by_family": {key: {"count": len(v), "accuracy": sum(v) / len(v)} for key, v in groups.items()},
            "by_template": {key: {"count": len(v), "accuracy": sum(v) / len(v)} for key, v in templates.items()},
            "by_learning_target": {key: {"count": len(v), "accuracy": sum(v) / len(v)} for key, v in targets.items()},
            "by_strategy_id": {key: {"count": len(v), "accuracy": sum(v) / len(v)} for key, v in strategies.items()},
            "raw": rows}
