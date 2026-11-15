"""Predeclared mastery and retention gates, independent of teaching decisions."""
from __future__ import annotations

from ..data.lessons import Lesson
from ..memory.continual import retention_gate
from ..curriculum.strategies import strategy_gate_reasons


def graduation(lesson: Lesson, assessments: dict, before: dict, after: dict,
               training: dict) -> list[str]:
    thresholds = lesson.manifest["graduation"]
    reasons = []
    if not training["complete"] or training["costs"]["parameter_delta_l2"] <= 0:
        reasons.append("incomplete training or no real parameter updates")
    for partition in ("transfer", "examination"):
        result = assessments.get(partition, {})
        accuracy = result.get("accuracy")
        if not result.get("count") or accuracy is None or accuracy < thresholds[partition]:
            reasons.append(f"{partition} mastery threshold not met")
        # Every observed family is gated, even if no family-specific override was supplied.
        for family, metric in result.get("by_family", {}).items():
            minimum = thresholds["per_family"].get(family, thresholds[partition])
            if metric["accuracy"] < minimum:
                reasons.append(f"{partition} family threshold not met: {family}")
        for family in thresholds["per_family"]:
            if family not in result.get("by_family", {}):
                reasons.append(f"{partition} missing required family: {family}")
    reasons += strategy_gate_reasons(lesson.manifest.get("strategy_learning"), assessments)
    reasons += retention_gate(before, after, minimum=thresholds["retention"],
                              max_drop=thresholds["max_retention_drop"])
    if not lesson.manifest["engineering_only"] and (
        thresholds["transfer"] <= 0 or thresholds["examination"] <= 0 or thresholds["retention"] <= 0
    ):
        reasons.append("official curriculum requires nonzero mastery and retention thresholds")
    return reasons
