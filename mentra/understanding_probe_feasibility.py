"""Read-only Foundation V1 understanding-probe feasibility audit.

Execute: python -m mentra.understanding_probe_feasibility
This uses the *actual* deterministic Foundation V1 split/generator. It does not
import torch, initialize a model, train, open sealed tests, or write files.
The report diagnoses test design; it never certifies learning/understanding.
"""
from __future__ import annotations

import json

from mentra.architecture_feasibility import read_contract
from mentra.foundation_harness import ALPHABET, split_for, payload


def audit_skill(skill: dict, train_max_total: int, t2_payload_bounds: list[int],
                context_size: int) -> dict:
    """Establish what is and is not testable under the frozen split."""
    split = split_for(skill)
    train_start_symbols = set("".join(split.train))
    selection_start_symbols = set("".join(split.selection))
    sealed_start_symbols = set("".join(split.sealed))
    assert len(train_start_symbols) == len(ALPHABET), "EXPECTED_FULL_TRAIN_COVERAGE"
    # Start sequences themselves are training prefixes, so every symbol in
    # train_start_symbols really appears in the task's training inputs.
    seen_in_train = train_start_symbols
    unseen_in_selection = selection_start_symbols - seen_in_train
    unseen_in_sealed = sealed_start_symbols - seen_in_train

    # Foundation's x has one header byte + the total payload minus one byte.
    # An input consuming all 64 positions cannot be position-shifted.
    long_lo, long_hi = t2_payload_bounds
    long_offsets = {n: context_size - (n + 1)
                    for n in range(long_lo, long_hi + 1)}
    assert min(long_offsets.values()) >= 0
    assert train_max_total == 24

    return {
        "skill": skill["id"],
        "family": skill["family"],
        "task_aware_cue": "~" + skill["cue"],
        "train_start_keys": len(split.train),
        "selection_start_keys": len(split.selection),
        "sealed_start_keys": len(split.sealed),
        "distinct_symbols_in_train_starts": len(seen_in_train),
        "distinct_symbols_in_selection_starts": len(selection_start_symbols),
        "new_symbols_in_selection_vs_training": "".join(sorted(unseen_in_selection)),
        "new_symbols_in_sealed_vs_training": "".join(sorted(unseen_in_sealed)),
        "unseen_symbol_probe_supported_by_frozen_split": bool(unseen_in_selection),
        "train_max_payload_length": train_max_total,
        "T2_test_payload_lengths": [long_lo, long_hi],
        "T2_lengths_with_no_possible_absolute_position_shift":
            [n for n, max_offset in long_offsets.items() if max_offset == 0],
        "max_T2_offset_at_shortest_long_length": long_offsets[long_lo],
        "evidence_label": "STATIC_PROBE_FEASIBILITY_NOT_MODEL_PERFORMANCE",
    }


def recurrence_start_only_exclusion_is_unsafe(spec: dict) -> dict:
    """Concrete construction: initial characters avoid j,k,l; output may not."""
    sum_rule = next(s for s in spec["skills"] if s["id"] == "S02")
    start = "ef"  # e=4, f=5: first recurrent output is j=9 under mod12 sum
    generated = payload(sum_rule, start, sum_rule["min_prefix"] + 1)
    witness = generated[:3]
    if witness != "efj":
        raise AssertionError("RECURRENCE_CLOSURE_WITNESS_CHANGED")
    return {
        "start": start,
        "first_three_generated_symbols": witness,
        "heldout_symbol_example": "j",
        "finding": "EXCLUDING_HELDOUT_SYMBOLS_FROM_STARTS_ALONE_DOES_NOT_EXCLUDE_THEM_FROM_TRAINING_OUTPUTS",
    }


def audit() -> dict:
    spec = read_contract()  # verifies exact frozen Git blob and no authorization
    if ALPHABET != spec["data"]["alphabet"]:
        raise AssertionError("ALPHABET_MISMATCH")
    skills = [
        audit_skill(skill, spec["data"]["train_payload_total_including_answer_max"],
                    spec["data"]["long_T2_payload_total"],
                    spec["model"]["context_size"])
        for skill in spec["skills"]
    ]
    if not all(not row["unseen_symbol_probe_supported_by_frozen_split"]
               for row in skills):
        raise AssertionError("FROZEN_SPLIT_SYMBOL_NOVELTY_ASSUMPTION_CHANGED")
    return {
        "status": "CURRENT_SPLIT_UNSEEN_SYMBOL_PROBE_NOT_CONSTRUCTIBLE",
        "model_initialized": False,
        "optimizer_steps": 0,
        "training_authorized": False,
        "frozen_contract_git_blob_sha1": "9e29c876ec584a629da3aa2fc056b532be0d47bf",
        "distinct_task_cues": len({s["task_aware_cue"] for s in skills}),
        "unseen_symbol_valid_skills": sum(
            s["unseen_symbol_probe_supported_by_frozen_split"] for s in skills),
        "genuine_rule_composition_rows_in_current_generator": 0,
        "composition_note": "Each original generator call is conditioned on one skill; multi-rule compositions require separate preregistration.",
        "recurrence_symbol_closure_counterexample":
            recurrence_start_only_exclusion_is_unsafe(spec),
        "T2_length_generalization_relative_to_train_max": True,
        "T2_position_shift_possible_at_every_length": all(
            not s["T2_lengths_with_no_possible_absolute_position_shift"] for s in skills),
        "per_skill": skills,
        "interpretation": (
            "Current validation cannot establish unseen-symbol-within-skill novelty; "
            "fixed start-tuple heldouts are not that test. A new prospective "
            "generator/split and shortcut controls require a separate approved "
            "protocol; do not retroactively change Foundation V1 or prior verdicts."
        ),
    }


def main() -> None:
    print(json.dumps(audit(), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
