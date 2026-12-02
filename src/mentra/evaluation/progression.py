"""Non-promoting, measurable gates for progressive next-token sequence lengths."""
from __future__ import annotations

import math

from ..data.next_token import PROGRESSION_GATE

CASES = ("uppercase", "lowercase")


def _next(result: dict) -> dict:
    return result.get("next_token", result)


def _at_stage(mapping: dict, stage: int) -> dict:
    return mapping.get(str(stage), mapping.get(stage, {}))


def _at_stage_case(mapping: dict, stage: int, case: str) -> dict:
    return mapping.get(f"{stage}:{case}", {})


def progression_gate(result: dict, stage: int, *, training_result: dict | None = None) -> dict:
    """Measurable readiness check; never proves learning or permits promotion.

    A passing result means thresholds are met on separate held-out data.  Prior
    stage retention, previous-skill review, raw-output review, and checkpoint
    acceptance remain separate required evidence; advancement is not automatic.
    """
    if type(stage) is not int or not 1 <= stage <= 26:
        raise ValueError("stage must be 1..26")
    next_token = _next(result)
    generation = result.get("generation", {})
    gate = PROGRESSION_GATE
    held_stage = _at_stage(next_token.get("by_stage", {}), stage)
    generation_stage = _at_stage(generation.get("by_stage", {}), stage)
    unfamiliar_stage = _at_stage(generation.get("unfamiliar_prefix_by_stage", {}), stage)
    accuracy = held_stage.get("accuracy", next_token.get("next_token_accuracy", 0.0))
    non_eos = next_token.get("non_eos_next_token_accuracy", 0.0)
    sequence = generation_stage.get("sequence_completion_accuracy", generation.get("sequence_completion_accuracy", 0.0))
    eos = generation_stage.get("eos_accuracy", generation.get("eos_accuracy", 0.0))
    unfamiliar = unfamiliar_stage.get("sequence_completion_accuracy",
                                      generation.get("unfamiliar_prefix", {}).get("sequence_completion_accuracy", 0.0))
    loss = next_token.get("loss", float("nan"))
    reasons: list[str] = []
    if not math.isfinite(float(loss)):
        reasons.append("non_finite_loss")
    if accuracy < gate["min_next_token_accuracy"]:
        reasons.append("next_token_accuracy_below_0.95")
    if non_eos < gate["min_non_eos_next_token_accuracy"]:
        reasons.append("non_eos_next_token_accuracy_below_0.95")
    if sequence < gate["min_sequence_completion_accuracy"]:
        reasons.append("sequence_completion_accuracy_below_0.95")
    if eos < gate["min_eos_accuracy"]:
        reasons.append("eos_accuracy_below_1.0")
    if unfamiliar < gate["min_unfamiliar_prefix_accuracy"]:
        reasons.append("unfamiliar_prefix_accuracy_below_0.95")
    case_results: dict[str, float] = {}
    cases_measured = bool(next_token.get("by_stage_case"))
    for case in CASES:
        value = _at_stage_case(next_token.get("by_stage_case", {}), stage, case).get("accuracy", float("nan"))
        case_results[case] = value
        if not math.isfinite(float(value)):
            cases_measured = False
            reasons.append(case + "_coverage_not_measured")
        elif value < gate["min_uppercase_accuracy" if case == "uppercase" else "min_lowercase_accuracy"]:
            reasons.append(case + "_accuracy_below_0.95")
    if not cases_measured:
        reasons.append("case_coverage_not_measured")
    memorization_gap = None
    memorization_checked = False
    if training_result is not None:
        training = _next(training_result)
        training_accuracy = _at_stage(training.get("by_stage", {}), stage).get(
            "accuracy", training.get("next_token_accuracy", float("nan")))
        if math.isfinite(float(training_accuracy)) and math.isfinite(float(accuracy)):
            memorization_gap = accuracy - float(training_accuracy)
            memorization_checked = True
            if memorization_gap < -gate["max_memorization_gap"]:
                reasons.append("heldout_accuracy_drop_exceeds_memorization_gap")
    return {
        "schema": "mentra-foundational-next-token-progression-gate-v1", "stage": stage,
        "sequence_length": stage, "thresholds_met": not reasons, "reasons": reasons,
        "next_token_accuracy": accuracy, "non_eos_next_token_accuracy": non_eos,
        "sequence_completion_accuracy": sequence, "eos_accuracy": eos,
        "unfamiliar_prefix_accuracy": unfamiliar, "case_accuracy": case_results,
        "cases_measured": cases_measured, "memorization_gap": memorization_gap,
        "memorization_gap_checked": memorization_checked,
        "memorization_gap_definition": gate["memorization_gap_definition"],
        "memorization_distinction": "separate training + held-out metrics; no claim that thresholds prove generalization",
        "retention_checked": False, "retention_max_loss_increase": gate["max_retention_loss_increase"],
        "retention_and_prior_skill_review_required_separately": True,
        "not_sufficient_for_checkpoint_acceptance": True, "automatic_advancement": False, "promotion": False,
        "next_stage_requires_fresh_gate_and_retention_review": stage < 26,
    }
