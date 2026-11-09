"""Prospective pair-query benchmark preflight, zero models / optimizer steps.

NOT a substitute for frozen Foundation V1 evaluation, and NOT authorized for
training. Unlike long continuous recurrence payloads, each held-out query
uses a pair absent from ALL scored training queries and demonstrations.
Context consists of a few *other* input-output examples, not a long history
that already contains the answer. All symbols remain in train vocabulary.

CLI: python -m mentra.pair_query_probe_preflight
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json

from mentra.architecture_feasibility import read_contract
from mentra.recurrence_orbit_feasibility import next_value

BENCHMARK = "MENTRA_PAIR_QUERY_PROSPECTIVE_V1"
DEMO_COUNTS = (2, 6)
REPLICAS = (0, 1)
SELECTION_PER_SKILL = 16


def fingerprint(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PairSplit:
    train: tuple[str, ...]
    selection: tuple[str, ...]
    sealed: tuple[str, ...]


def partition(skill_id: str, alphabet: str) -> PairSplit:
    """Fixed disjoint query-pair split; sealed target rows are not generated."""
    states = ["".join(pair) for pair in product(alphabet, repeat=2)]
    ranked = sorted(states, key=lambda state: (
        fingerprint(f"{BENCHMARK}|{skill_id}|{state}"), state))
    withheld = len(states) // 4
    if len(states) != 144 or withheld != 36:
        raise AssertionError("EXPECTED_12_SYMBOL_UNIVERSE")
    selection = tuple(ranked[:SELECTION_PER_SKILL])
    sealed = tuple(ranked[SELECTION_PER_SKILL:withheld])
    train = tuple(ranked[withheld:])
    if not (len(train), len(selection), len(sealed)) == (108, 16, 20):
        raise AssertionError("PAIR_PARTITION_COUNTS_CHANGED")
    if set(train) & set(selection) or set(train) & set(sealed) or set(selection) & set(sealed):
        raise AssertionError("PAIR_SPLIT_OVERLAP")
    if set("".join(train)) != set(alphabet):
        raise AssertionError("SYMBOL_COVERAGE_FAIL")
    return PairSplit(train, selection, sealed)


def correct_target(skill: dict, state: str, alphabet: str) -> str:
    if skill["family"] != "modular_recurrence":
        raise ValueError("REQUIRES_MODULAR_RECURRENCE")
    if len(state) != 2 or any(c not in alphabet for c in state):
        raise ValueError("INVALID_INPUT_STATE")
    a, b = (alphabet.index(c) for c in state)
    return alphabet[next_value(skill["operation"], a, b, len(alphabet))]


def select_demonstrations(skill_id: str, train: tuple[str, ...],
                          query: str, count: int, replica: int) -> tuple[str, ...]:
    if count not in DEMO_COUNTS or replica not in REPLICAS:
        raise ValueError("UNREGISTERED_DEMO_SETTING")
    options = [state for state in train if state != query]
    chosen = sorted(options, key=lambda state: (
        fingerprint(f"{BENCHMARK}|examples|{skill_id}|{query}|{count}|{replica}|{state}"),
        state))[:count]
    if len(chosen) != count or len(set(chosen)) != count or query in chosen:
        raise AssertionError("INVALID_DEMONSTRATION_SELECTION")
    return tuple(chosen)


def make_case(skill: dict, alphabet: str, split: PairSplit,
              phase: str, query: str, demo_count: int, replica: int) -> dict:
    if phase not in ("train", "selection"):
        raise ValueError("SEALED_AND_UNKNOWN_PHASES_ARE_NOT_EXPOSED")
    allowed = split.train if phase == "train" else split.selection
    if query not in allowed:
        raise ValueError("QUERY_OUTSIDE_REQUESTED_PHASE")
    demos = select_demonstrations(skill["id"], split.train, query, demo_count, replica)
    if set(demos) & set(split.selection) or set(demos) & set(split.sealed):
        raise AssertionError("WITHHELD_QUERY_LEAKED_IN_DEMONSTRATIONS")
    header = "~" + skill["cue"]
    segments = [state + ">" + correct_target(skill, state, alphabet) for state in demos]
    prompt = header + "|" + "|".join(segments) + "|" + query + ">"
    target = correct_target(skill, query, alphabet)
    if len(prompt) >= 64:
        raise AssertionError("PROMPT_EXCEEDS_EXISTING_64_CONTEXT")
    if any(state == query for state in demos):
        raise AssertionError("TEST_PAIR_ALREADY_DEMONSTRATED")
    if phase == "selection" and query in split.train:
        raise AssertionError("HELDOUT_QUERY_IN_TRAIN")
    return {
        "skill": skill["id"],
        "phase": phase,
        "query_pair": query,
        "demo_pairs": demos,
        "demo_count": demo_count,
        "replica": replica,
        "prompt": prompt,
        "target": target,
        "input_positions": len(prompt),
        "correct_formula_is_known_by_generator": True,
    }


def build_rows(skill: dict, alphabet: str, phase: str) -> list[dict]:
    if phase not in ("train", "selection"):
        raise ValueError("ONLY_TRAIN_AND_SELECTION_ALLOWED")
    split = partition(skill["id"], alphabet)
    queries = split.train if phase == "train" else split.selection
    return [
        make_case(skill, alphabet, split, phase, query, count, replica)
        for query in queries for count in DEMO_COUNTS for replica in REPLICAS
    ]


def audit_skill(skill: dict, alphabet: str, candidate_rules: tuple[dict, ...]) -> dict:
    split = partition(skill["id"], alphabet)
    train = build_rows(skill, alphabet, "train")
    selection = build_rows(skill, alphabet, "selection")
    train_queries = {case["query_pair"] for case in train}
    eval_queries = {case["query_pair"] for case in selection}
    train_demonstrations = {state for case in train for state in case["demo_pairs"]}
    eval_demonstrations = {state for case in selection for state in case["demo_pairs"]}
    if len(train) != 108 * len(DEMO_COUNTS) * len(REPLICAS):
        raise AssertionError("TRAIN_COUNT_CHANGED")
    if len(selection) != 16 * len(DEMO_COUNTS) * len(REPLICAS):
        raise AssertionError("SELECTION_COUNT_CHANGED")
    if not eval_queries.isdisjoint(train_queries | train_demonstrations | eval_demonstrations):
        raise AssertionError("EXACT_EVALUATION_QUERY_PAIR_LEAK")
    if not all(case["input_positions"] <= 64 for case in train + selection):
        raise AssertionError("CONTEXT_EXCEEDED")
    if not all(case["target"] == correct_target(skill, case["query_pair"], alphabet)
               for case in train + selection):
        raise AssertionError("GENERATOR_INCONSISTENT")
    # An explicit source-task dictionary has no answer for ANY selection query.
    dictionary = {case["query_pair"]: case["target"] for case in train}
    if any(query in dictionary for query in eval_queries):
        raise AssertionError("LOOKUP_BACKDOOR_PRESENT")
    if any(case["query_pair"] in case["demo_pairs"] for case in selection):
        raise AssertionError("QUERY_REPEATED_IN_OWN_CONTEXT")
    # Checks are selection only; never build target rows for sealed queries.
    label_counts = Counter(case["target"] for case in train)
    majority = min(alphabet, key=lambda c: (-label_counts[c], c))
    majority_correct = sum(case["target"] == majority for case in selection)
    last_demo_copy_correct = sum(
        case["target"] == correct_target(skill, case["demo_pairs"][-1], alphabet)
        for case in selection)
    if len(candidate_rules) != 5 or len({r["id"] for r in candidate_rules}) != 5:
        raise AssertionError("CANDIDATE_RULE_FAMILY_CHANGED")
    # Pure structural feasibility: could the *demonstrations* identify the
    # generating operation without the unique digit cue? No model is evaluated.
    neutral_id = {}
    for count in DEMO_COUNTS:
        subset = [row for row in selection if row["demo_count"] == count]
        identifiable = 0
        for row in subset:
            matches = [
                candidate["id"] for candidate in candidate_rules
                if all(correct_target(candidate, state, alphabet)
                       == correct_target(skill, state, alphabet)
                       for state in row["demo_pairs"])
            ]
            if skill["id"] not in matches:
                raise AssertionError("TRUE_RULE_EXCLUDED_BY_DEMONSTRATIONS")
            identifiable += int(len(matches) == 1)
        neutral_id[str(count)] = {
            "unique_rule_demonstration_sets": identifiable,
            "total_demonstration_sets": len(subset),
            "identifiable_fraction": identifiable / len(subset),
        }
    return {
        "skill": skill["id"],
        "task_cue": "~" + skill["cue"],
        "training_query_pairs": len(split.train),
        "selection_query_pairs": len(split.selection),
        "sealed_query_pairs_count_only": len(split.sealed),
        "train_cases": len(train),
        "selection_cases": len(selection),
        "input_lengths": sorted(set(row["input_positions"] for row in train + selection)),
        "demo_counts": list(DEMO_COUNTS),
        "lookup_available_on_selection": 0,
        "evaluation_query_repeated_in_any_training_example": False,
        "evaluation_query_shown_in_own_demos": False,
        "majority_label_selection_accuracy": majority_correct / len(selection),
        "copy_last_demo_selection_accuracy": last_demo_copy_correct / len(selection),
        "generator_analytic_formula_accuracy": 1.0,
        "neutral_cue_identifiability_structural_only": neutral_id,
        "train_query_split_sha256": fingerprint("|".join(split.train)),
        "selection_query_split_sha256": fingerprint("|".join(split.selection)),
        "sealed_query_key_hash_only": fingerprint("|".join(split.sealed)),
        "train_data_sha256": fingerprint("|".join(
            row["prompt"] + row["target"] for row in train)),
        "selection_data_sha256": fingerprint("|".join(
            row["prompt"] + row["target"] for row in selection)),
        "status": "FEASIBLE_STATIC_TASK_AWARE_PAIR_EXTRAPOLATION",
    }


def audit() -> dict:
    spec = read_contract()
    alphabet = spec["data"]["alphabet"]
    candidate_rules = tuple(s for s in spec["skills"] if s["family"] == "modular_recurrence")
    rows = [
        audit_skill(skill, alphabet, candidate_rules)
        for skill in candidate_rules
    ]
    if len(rows) != 5:
        raise AssertionError("EXPECTED_FIVE_RECURRENCE_SKILLS")
    return {
        "benchmark": BENCHMARK,
        "status": "EXPLORATORY_PROBE_DESIGN_NOT_A_FOUNDATION_V1_GATE",
        "training_authorized": False,
        "model_initialized": False,
        "optimizer_steps": 0,
        "sealed_cases_scored": False,
        "rule_level_only": True,
        "not_demonstrated": (
            "A trained student generalizes to withheld pairs; uncued rule inference; "
            "unseen alphabet symbols; retention; savings vs scratch; language understanding"
        ),
        "skills": rows,
    }


def main() -> None:
    print(json.dumps(audit(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
