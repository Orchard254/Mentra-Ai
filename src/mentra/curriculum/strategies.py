"""Teacher-supplied discovery strategies, separate from model-generated responses.

A strategy explanation is evidence of instructional exposure, not proof that a
student applied that procedure. Unassisted transfer is scored independently.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

PHASES = ("notice", "compare", "hypothesize", "verify", "apply")
TARGETS = ("solution", "strategy")


@dataclass(frozen=True)
class StrategyInstruction:
    id: str
    target: str
    steps: tuple[tuple[str, str], ...]
    review_phase: str


def _text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 500:
        raise ValueError(f"strategy {name} must be nonempty text of at most 500 characters")
    return value


def parse_strategy(value: dict) -> StrategyInstruction:
    """Validate the five-phase teacher explanation without inferring neural reasoning."""
    if not isinstance(value, dict) or set(value) != {"id", "target", "steps", "review_phase"}:
        raise ValueError("strategy requires id, target, steps, and review_phase")
    identifier = _text(value["id"], "id")
    if value["target"] not in TARGETS:
        raise ValueError("unknown strategy learning target")
    steps = value["steps"]
    if not isinstance(steps, list) or len(steps) != 5:
        raise ValueError("strategy requires exactly five ordered phases")
    parsed = []
    for i, step in enumerate(steps):
        if not isinstance(step, dict) or set(step) != {"phase", "text"} or step["phase"] != PHASES[i]:
            raise ValueError("expected notice/compare/hypothesize/verify/apply in order")
        parsed.append((step["phase"], _text(step["text"], step["phase"])))
    if value["review_phase"] not in PHASES:
        raise ValueError("review_phase must be a discovery phase")
    return StrategyInstruction(identifier, value["target"], tuple(parsed), value["review_phase"])


def validate_strategy_contract(value: dict) -> None:
    """Require two independently tested learning targets and nonzero mastery gates."""
    fields = {"id", "required_targets", "minimum_transfer", "minimum_examination"}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("invalid strategy_learning contract")
    _text(value["id"], "contract id")
    if value["required_targets"] != list(TARGETS):
        raise ValueError("strategy lessons must teach both solution and strategy targets")
    for key in ("minimum_transfer", "minimum_examination"):
        number = value[key]
        if type(number) not in (int, float) or not math.isfinite(number) or not 0 < number <= 1:
            raise ValueError(f"{key} must lie in (0, 1]")


def strategy_guidance(strategy: StrategyInstruction | None, level: int) -> list[str]:
    """Uncover the noticing step first, then the complete method after failed attempts."""
    if strategy is None or level < 2:
        return []
    steps = strategy.steps[:1] if level == 2 else strategy.steps
    return [f"Discovery {phase}: {step}" for phase, step in steps]


def strategy_gate_reasons(contract: dict | None, assessments: dict) -> list[str]:
    """Do not let a good answer score hide failure to use the discovery strategy."""
    if contract is None:
        return []
    failures = []
    for partition in ("transfer", "examination"):
        targets = assessments.get(partition, {}).get("by_learning_target", {})
        for target in contract["required_targets"]:
            metric = targets.get(target, {})
            score = metric.get("accuracy")
            if not metric.get("count") or score is None or score < contract[f"minimum_{partition}"]:
                failures.append(f"{partition} {target} strategy-learning threshold not met")
    return failures
