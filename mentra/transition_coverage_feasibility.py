"""Static deterministic two-back lookup coverage, no model or optimizer.

Run: python -m mentra.transition_coverage_feasibility

Enumerates the *reachable support* of Foundation V1 training examples (not
examples actually sampled by any training run). Uses training keys only to
build a finite dictionary from two immediately preceding payload tokens to
the next payload token, separately for each recurrence skill. Scores the
dictionary solely on the designated selection keys, NEVER the sealed keys.
A perfect lookup is a benchmark weakness, not evidence of learned memorization.
"""
from __future__ import annotations

import json
from itertools import permutations

from mentra.architecture_feasibility import read_contract
from mentra.foundation_harness import ALPHABET, eval_lengths, orders, payload, split_for


def _training_lookup(skill: dict, training_keys: tuple[str, ...],
                     train_total_max: int) -> dict[str, str]:
    if skill["family"] != "modular_recurrence":
        raise ValueError("ONLY_TWO_BACK_RECURRENCE_SUPPORTED")
    mapping: dict[str, str] = {}
    for key in training_keys:
        for start_tuple in permutations(key):
            start = "".join(start_tuple)
            for total in range(skill["min_prefix"] + 1, train_total_max + 1):
                sequence = payload(skill, start, total)
                # A scored target at payload index i is determined by [i-2:i].
                for i in range(skill["min_prefix"], total):
                    context = sequence[i - 2:i]
                    target = sequence[i]
                    existing = mapping.get(context)
                    if existing is not None and existing != target:
                        raise AssertionError("NONDETERMINISTIC_TWO_BACK_TARGET")
                    mapping[context] = target
    return mapping


def audit_recurrence(skill: dict, train_total_max: int) -> dict:
    split = split_for(skill)
    training_lookup = _training_lookup(skill, split.train, train_total_max)
    selection_rows: dict[str, dict] = {}
    for label, long in (("T1", False), ("T2", True)):
        rows = 0
        correct = 0
        unseen = set()
        for key in split.selection:  # NEVER access split.sealed contents
            for start in orders(key, skill["id"]):
                for total in eval_lengths(skill, long):
                    sequence = payload(skill, start, total)
                    two_back = sequence[-3:-1]
                    expected = sequence[-1]
                    rows += 1
                    predicted = training_lookup.get(two_back)
                    if predicted is None:
                        unseen.add(two_back)
                    else:
                        correct += int(predicted == expected)
                        if predicted != expected:
                            raise AssertionError("INCONSISTENT_RULE_TARGET")
        selection_rows[label] = {
            "selection_start_keys": len(split.selection),
            "evaluated_prefix_rows_excluding_position_duplicates": rows,
            "support_covered_rows": correct,
            "lookup_coverage_fraction": correct / rows,
            "unseen_two_back_contexts": "".join([]) if not unseen else sorted(unseen),
            "all_selection_states_in_training_support": correct == rows,
        }
    return {
        "skill": skill["id"],
        "task_cue": "~" + skill["cue"],
        "training_unordered_start_keys": len(split.train),
        "training_support_two_back_pairs": len(training_lookup),
        "possible_two_back_pairs": len(ALPHABET) ** 2,
        "T1": selection_rows["T1"],
        "T2": selection_rows["T2"],
        "claim_scope": "REACHABLE_TRAINING_SUPPORT_ONLY_NOT_OBSERVED_OPTIMIZER_BATCHES",
    }


def audit() -> dict:
    spec = read_contract()
    if spec["data"]["alphabet"] != ALPHABET:
        raise AssertionError("ALPHABET_MISMATCH")
    rows = [
        audit_recurrence(skill, spec["data"]["train_payload_total_including_answer_max"])
        for skill in spec["skills"] if skill["family"] == "modular_recurrence"
    ]
    if len(rows) != 5:
        raise AssertionError("RECURRENCE_SKILL_REGISTRY_CHANGED")
    return {
        "status": "CURRENT_SELECTION_LOOKUP_CONTROL_FEASIBLE",
        "model_initialized": False,
        "optimizer_steps": 0,
        "training_authorized": False,
        "source": "FROZEN_FOUNDATION_V1_GENERATORS_AND_TRAIN_START_KEYS",
        "sealed_keys_scored": False,
        "all_recurrence_skills_fully_covered":
            all(x[k]["all_selection_states_in_training_support"]
                for x in rows for k in ("T1", "T2")),
        "finding": (
            "A cue-specific two-token dictionary constructed from possible "
            "scored training examples covers existing T1/T2 selection states. "
            "This invalidates any interpretation that those selection scores "
            "alone prove an unseen two-back mathematical transition was inferred. "
            "It does not show what a trained neural model would learn or observe."
        ),
        "recurrence_skills": rows,
    }


def main() -> None:
    print(json.dumps(audit(), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
