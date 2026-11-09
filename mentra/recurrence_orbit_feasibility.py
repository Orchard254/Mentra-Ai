"""Exhaustive two-back recurrence state-cycle feasibility proof; no training.

Run: python -m mentra.recurrence_orbit_feasibility

An autoregressive T2 answer that has already appeared as an identical
(two-back state, next token) inside its own visible prompt can be supplied
by copying, without an inference of the arithmetic rule. We prove this for
all 12*12 states, not only heldout starts or a sampled set of model runs.
"""
from __future__ import annotations

from collections import Counter
import json

from mentra.architecture_feasibility import read_contract


def next_value(operation: str, a: int, b: int, modulus: int) -> int:
    operations = {
        "sum": a + b,
        "difference": a - b,
        "weighted_ab": a + 2 * b,
        "weighted_ba": 2 * a + b,
        "affine": a + 2 * b + 1,
    }
    if operation not in operations:
        raise ValueError("UNKNOWN_RECURRENCE_OPERATION")
    return operations[operation] % modulus


def orbit(operation: str, a: int, b: int, modulus: int = 12) -> dict:
    if modulus < 2 or not (0 <= a < modulus and 0 <= b < modulus):
        raise ValueError("INVALID_ORBIT_STATE")
    seen = {}
    state = (a, b)
    while state not in seen:
        if len(seen) > modulus * modulus:
            raise AssertionError("FINITE_STATE_BOUND_VIOLATED")
        seen[state] = len(seen)
        state = (state[1], next_value(operation, state[0], state[1], modulus))
    first = seen[state]
    return {
        "unique_states_before_repetition": len(seen),
        "transient_length": first,
        "cycle_length": len(seen) - first,
    }


def repeated_target_visible(payload: str) -> bool:
    """Final predicted transition must be present in prompt with its output.

    The final output is payload[-1], and the final input state is
    payload[-3:-1]. A previous state match at transition index 2..len-2
    reveals the answer as an input token. This is a strict context-only
    lookup witness, not a trained model's prediction.
    """
    if len(payload) < 3:
        raise ValueError("PAYLOAD_TOO_SHORT")
    state = payload[-3:-1]
    answer = payload[-1]
    return any(
        payload[i - 2:i] == state and payload[i] == answer
        for i in range(2, len(payload) - 1)
    )


def audit() -> dict:
    spec = read_contract()  # frozen git blob + training-authorization checks
    from mentra.foundation_harness import payload, split_for, orders

    m = len(spec["data"]["alphabet"])
    limits = spec["data"]["long_T2_payload_total"]
    if (m, limits) != (12, [48, 63]):
        raise AssertionError("EXPECTED_FROZEN_RULE_DOMAIN")
    rows = []
    for skill in spec["skills"]:
        if skill["family"] != "modular_recurrence":
            continue
        op = skill["operation"]
        states = [orbit(op, a, b, m) for a in range(m) for b in range(m)]
        stats = {
            "max_cycle_length": max(x["cycle_length"] for x in states),
            "max_transient_length": max(x["transient_length"] for x in states),
            "max_unique_states_before_repeat":
                max(x["unique_states_before_repetition"] for x in states),
            "cycle_length_histogram":
                {str(k): v for k, v in sorted(Counter(
                    x["cycle_length"] for x in states).items())},
        }
        split = split_for(skill)
        total, visible = 0, 0
        by_length = {}
        for length in range(limits[0], limits[1] + 1):
            n, match = 0, 0
            for key in split.selection:  # do NOT inspect terminal sealed keys
                for start in orders(key, skill["id"]):
                    sequence = payload(skill, start, length)
                    n += 1
                    match += int(repeated_target_visible(sequence))
            by_length[str(length)] = {"rows": n, "repeated_in_input": match}
            total += n
            visible += match
        if total == 0 or visible != total:
            raise AssertionError("LONG_SELECTION_CONTEXT_LOOKUP_NOT_UNIVERSAL")
        rows.append({
            "skill": skill["id"],
            "operation": op,
            "domain_state_count": m * m,
            **stats,
            "T2_selection_cases": total,
            "T2_prior_identical_transition_and_answer_visible": visible,
            "T2_in_context_lookup_coverage": visible / total,
            "T2_by_length": by_length,
            "proof": (
                "All modulo-12 pair states were exhausted; the current T2 "
                "selection cases were independently checked for exact earlier "
                "state and next-symbol evidence within the visible payload."
            ),
        })
    if len(rows) != 5:
        raise AssertionError("FIVE_RECURRENCE_RULES_EXPECTED")
    return {
        "status": "ALL_EXISTING_LONG_RECURRENCE_SELECTION_CASES_CONTEXT_LOOKUP_SOLVABLE",
        "algorithm": "EXACT_TWO_BACK_STATE_IN_PROMPT_REUSE",
        "model_loaded": False,
        "optimizer_steps": 0,
        "training_authorized": False,
        "sealed_cases_inspected": False,
        "scope": "DETERMINISTIC_RULE_GENERATORS_NOT_OBSERVED_MODEL_BEHAVIOR",
        "skills": rows,
    }


def main() -> None:
    print(json.dumps(audit(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
