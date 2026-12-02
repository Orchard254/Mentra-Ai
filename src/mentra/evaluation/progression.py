"""Non-promoting, measurable gates for progressive next-token sequence lengths.

Unavailable metrics are explicitly ``not_applicable`` (never 0, never silently
passed); stage 1 has no non-empty unfamiliar prefix. Passing never advances
automatically, never promotes, and retention review remains separate.
"""
from __future__ import annotations

import math

from ..data.next_token import NOT_APPLICABLE, PROGRESSION_GATE

CASES = ("uppercase", "lowercase")


def _next(result: dict) -> dict:
    return result.get("next_token", result)


def _at_stage(mapping: dict, stage: int) -> dict:
    return mapping.get(str(stage), mapping.get(stage, {}))


def _at_stage_case(mapping: dict, stage: int, case: str) -> dict:
    return mapping.get(f"{stage}:{case}", {})


def _num(value, default=float("nan")) -> float:
    if value == NOT_APPLICABLE or value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def progression_gate(result: dict, stage: int, *, training_result: dict | None = None,
                     retention: dict | None = None) -> dict:
    """Measurable readiness check; never proves learning or permits promotion.

    A ``not_applicable`` metric is neither passed nor failed; it is reported.
    Stage-1 unfamiliar-prefix continuation is not required (no non-empty
    prefix exists). Prior-stage retention, previous-skill review, raw-output
    review, and checkpoint acceptance remain separate; no auto advancement.
    """
    if type(stage) is not int or not 1 <= stage <= 26:
        raise ValueError("stage must be 1..26")
    next_token = _next(result)
    generation = result.get("generation", {})
    gate = PROGRESSION_GATE
    held_stage = _at_stage(next_token.get("by_stage", {}), stage)
    generation_stage = _at_stage(generation.get("by_stage", {}), stage)
    unfamiliar_stage = _at_stage(generation.get("unfamiliar_prefix_by_stage", {}), stage)
    accuracy = held_stage.get("accuracy", next_token.get("next_token_accuracy", NOT_APPLICABLE))
    non_eos = next_token.get("non_eos_next_token_accuracy", NOT_APPLICABLE)
    sequence = generation_stage.get("sequence_completion_accuracy",
                                    generation.get("sequence_completion_accuracy", NOT_APPLICABLE))
    eos = generation_stage.get("eos_accuracy", generation.get("eos_accuracy", NOT_APPLICABLE))
    loss = next_token.get("loss", float("nan"))
    reasons: list[str] = []

    def require(value, threshold: float, name: str) -> None:
        if value == NOT_APPLICABLE or value is None:
            return  # unavailable, not silently passed; reported separately
        if not math.isfinite(_num(value)) or _num(value) < threshold:
            reasons.append(name)

    if not math.isfinite(_num(loss)):
        reasons.append("non_finite_loss")
    require(accuracy, gate["min_next_token_accuracy"], "next_token_accuracy_below_0.95")
    require(non_eos, gate["min_non_eos_next_token_accuracy"], "non_eos_next_token_accuracy_below_0.95")
    require(sequence, gate["min_sequence_completion_accuracy"], "sequence_completion_accuracy_below_0.95")
    require(eos, gate["min_eos_accuracy"], "eos_accuracy_below_1.0")

    # Unfamiliar-prefix continuation: not_applicable at stage 1 (no k>=1 prefix).
    if stage == 1:
        unfamiliar = NOT_APPLICABLE
        unfamiliar_applicable = False
    else:
        unfamiliar = unfamiliar_stage.get(
            "sequence_completion_accuracy",
            generation.get("unfamiliar_prefix", {}).get("sequence_completion_accuracy", NOT_APPLICABLE))
        unfamiliar_applicable = unfamiliar not in (NOT_APPLICABLE, None)
        require(unfamiliar, gate["min_unfamiliar_prefix_accuracy"], "unfamiliar_prefix_accuracy_below_0.95")

    case_results: dict[str, float | str] = {}
    cases_measured = bool(next_token.get("by_stage_case"))
    for case in CASES:
        raw = _at_stage_case(next_token.get("by_stage_case", {}), stage, case).get("accuracy", NOT_APPLICABLE)
        if raw == NOT_APPLICABLE or raw is None or not math.isfinite(_num(raw)):
            case_results[case] = NOT_APPLICABLE
            cases_measured = False
            reasons.append(case + "_coverage_not_measured")
        else:
            value = _num(raw)
            case_results[case] = value
            if value < gate["min_uppercase_accuracy" if case == "uppercase" else "min_lowercase_accuracy"]:
                reasons.append(case + "_accuracy_below_0.95")
    if not cases_measured:
        reasons.append("case_coverage_not_measured")

    memorization_gap = NOT_APPLICABLE
    memorization_checked = False
    if training_result is not None:
        training = _next(training_result)
        training_accuracy = _num(_at_stage(training.get("by_stage", {}), stage).get(
            "accuracy", training.get("next_token_accuracy", NOT_APPLICABLE)))
        if math.isfinite(training_accuracy) and math.isfinite(_num(accuracy)):
            memorization_gap = _num(accuracy) - training_accuracy
            memorization_checked = True
            if memorization_gap < -gate["max_memorization_gap"]:
                reasons.append("heldout_accuracy_drop_exceeds_memorization_gap")

    retention_checked = retention is not None
    if retention_checked:
        max_increase = gate["max_retention_loss_increase"]
        for key, metrics in retention.items():
            change = _num(metrics.get("loss_change", metrics.get("retention_loss_increase", NOT_APPLICABLE)))
            if not math.isfinite(change) or change > max_increase or metrics.get("retained") is False:
                reasons.append("retention_failed:" + str(key))

    return {
        "schema": "mentra-foundational-next-token-progression-gate-v1", "stage": stage,
        "sequence_length": stage, "thresholds_met": not reasons, "reasons": reasons,
        "not_applicable": NOT_APPLICABLE,
        "next_token_accuracy": accuracy, "non_eos_next_token_accuracy": non_eos,
        "sequence_completion_accuracy": sequence, "eos_accuracy": eos,
        "unfamiliar_prefix_accuracy": unfamiliar, "unfamiliar_prefix_applicable": unfamiliar_applicable,
        "unfamiliar_prefix_not_applicable_at_stage_1": stage == 1,
        "case_accuracy": case_results, "cases_measured": cases_measured,
        "memorization_gap": memorization_gap, "memorization_gap_checked": memorization_checked,
        "memorization_gap_definition": gate["memorization_gap_definition"],
        "memorization_distinction": "separate training + held-out metrics; no claim that thresholds prove generalization or semantic understanding",
        "retention_checked": retention_checked, "retention_max_loss_increase": gate["max_retention_loss_increase"],
        "retention_and_prior_skill_review_required_separately": True,
        "not_sufficient_for_checkpoint_acceptance": True, "automatic_advancement": False, "promotion": False,
        "next_stage_requires_fresh_gate_and_retention_review": stage < 26,
    }
