"""Neutral-cue, global-pair-holdout feasibility only; ZERO optimizer steps.

This is an *additional research diagnostic*, not a Foundation V1 gate and not
a training implementation. A task-specific digit is replaced by "~?".
Six input-output demonstrations uniquely identify the correct operation
among five known candidates in the frozen synthetic rule registry.

Important: a ZERO-TRAINED symbolic program can enumerate the five operations
and solve all valid cases. Thus this probe tests neural task inference if
the student eventually runs, but cannot alone prove acquisition of NEW rules.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json

from mentra.architecture_feasibility import read_contract
from mentra.pair_query_probe_preflight import (
    correct_target, fingerprint, select_demonstrations,
)

STUDY_ID = "MENTRA_NEUTRAL_RULE_PROBE_V1"
DEMONSTRATIONS = 6
REPLICAS = (0, 1)


@dataclass(frozen=True)
class PublicSplit:
    train: tuple[str, ...]
    selection: tuple[str, ...]
    public_reserved: tuple[str, ...]


def global_split(alphabet: str) -> PublicSplit:
    """Public, deterministic partition. 'Reserved' is NOT cryptographically sealed.

    The terminal study needs a withheld private seed / external key custodian,
    which is NOT provided by this module. Do not call public_reserved sealed.
    """
    if alphabet != "abcdefghijkl":
        raise ValueError("GLOBAL_SPLIT_ALPHABET_CHANGED")
    states = ("".join(pair) for pair in product(alphabet, repeat=2))
    ranked = sorted(states, key=lambda state: (
        fingerprint(f"{STUDY_ID}|global|{state}"), state))
    return PublicSplit(tuple(ranked[36:]), tuple(ranked[:16]),
                       tuple(ranked[16:36]))


def rule_compatible(rule: dict, examples: tuple[tuple[str, str], ...],
                    alphabet: str) -> bool:
    return all(correct_target(rule, pair, alphabet) == output
               for pair, output in examples)


def matching_rules(examples: tuple[tuple[str, str], ...],
                   candidates: tuple[dict, ...], alphabet: str) -> tuple[str, ...]:
    return tuple(rule["id"] for rule in candidates
                 if rule_compatible(rule, examples, alphabet))


def construct_row(skill: dict, query: str, phase: str, replica: int,
                  partition: PublicSplit, candidates: tuple[dict, ...],
                  alphabet: str) -> dict:
    if phase not in ("train", "selection"):
        raise ValueError("NO_RESERVED_OR_UNREGISTERED_PHASE")
    allowed = partition.train if phase == "train" else partition.selection
    if query not in allowed:
        raise ValueError("QUERY_OUTSIDE_PHASE")
    if replica not in REPLICAS:
        raise ValueError("INVALID_REPLICA")
    demos = select_demonstrations(
        skill["id"], partition.train, query, DEMONSTRATIONS, replica)
    examples = tuple((pair, correct_target(skill, pair, alphabet))
                     for pair in demos)
    possible = matching_rules(examples, candidates, alphabet)
    if possible != (skill["id"],):
        raise AssertionError(
            f"NEUTRAL_DEMONSTRATIONS_NOT_UNIQUE:{skill['id']}:{query}:{replica}:{possible}")
    if query in demos or any(pair not in partition.train for pair in demos):
        raise AssertionError("DEMONSTRATION_OR_QUERY_LEAK")
    prompt = "~?|" + "|".join(pair + ">" + output
                            for pair, output in examples) + "|" + query + ">"
    answer = correct_target(skill, query, alphabet)
    if len(prompt) != 36 or len(prompt) >= 64:
        raise AssertionError("PROMPT_CONTEXT_MISMATCH")
    if prompt.count(query + ">") != 1:
        # The exact query/output demonstration cannot already be in this input.
        raise AssertionError("QUERY_PAIR_REPEATED_IN_PROMPT")
    return {
        "source_rule_id_for_audit_only": skill["id"],
        "phase": phase, "replica": replica, "query_pair": query,
        "demonstrations": examples, "prompt": prompt, "target": answer,
        "compatible_candidate_rules": possible,
    }


def audit() -> dict:
    spec = read_contract()
    alphabet = spec["data"]["alphabet"]
    partition = global_split(alphabet)
    candidates = tuple(skill for skill in spec["skills"]
                       if skill["family"] == "modular_recurrence")
    if len(candidates) != 5 or len({s["id"] for s in candidates}) != 5:
        raise AssertionError("CANDIDATE_FAMILY_CHANGED")
    all_train, all_selection = [], []
    for skill in candidates:
        for phase, keys, destination in (
            ("train", partition.train, all_train),
            ("selection", partition.selection, all_selection)
        ):
            for query in keys:
                for replica in REPLICAS:
                    destination.append(construct_row(
                        skill, query, phase, replica, partition, candidates, alphabet))
    if len(all_train) != 1080 or len(all_selection) != 160:
        raise AssertionError("EXPECTED_GLOBAL_CASE_COUNTS")
    train_queries = {r["query_pair"] for r in all_train}
    selection_queries = {r["query_pair"] for r in all_selection}
    all_demo_pairs = {p for row in all_train + all_selection
                      for p, _ in row["demonstrations"]}
    if selection_queries & (train_queries | all_demo_pairs):
        raise AssertionError("GLOBAL_HELDOUT_PAIR_LEAKAGE")
    if set(partition.public_reserved) & (train_queries | selection_queries | all_demo_pairs):
        raise AssertionError("PUBLIC_RESERVE_PAIR_LEAKAGE")
    train_prompts = {r["prompt"] for r in all_train}
    select_prompts = {r["prompt"] for r in all_selection}
    if train_prompts & select_prompts:
        raise AssertionError("GLOBAL_EXACT_PROMPT_LEAKAGE")
    if any(row["prompt"][:2] != "~?" for row in all_train + all_selection):
        raise AssertionError("TASK_CUE_PRESENT")
    # This is an intentionally STRONG no-gradient oracle: if a five-rule
    # candidate enumerator passes at 100%, a student's accuracy cannot by
    # itself prove novel rule learning.
    oracle_correct = 0
    for row in all_selection:
        matches = matching_rules(row["demonstrations"], candidates, alphabet)
        if len(matches) != 1:
            raise AssertionError("NONUNIQUE_INFERENCE_ORACLE")
        matched = next(s for s in candidates if s["id"] == matches[0])
        oracle_correct += int(
            correct_target(matched, row["query_pair"], alphabet) == row["target"])
    return {
        "study": STUDY_ID,
        "status": "STRUCTURALLY_VALID_KNOWN_RULE_INFERENCE_ONLY",
        "training_authorized": False,
        "model_initialized": False,
        "optimizer_steps": 0,
        "terminal_test_is_cryptographically_sealed": False,
        "public_reserved_pairs": len(partition.public_reserved),
        "train_query_pairs_shared_across_all_rules": len(partition.train),
        "selection_query_pairs_shared_across_all_rules": len(partition.selection),
        "train_rows": len(all_train),
        "selection_rows": len(all_selection),
        "neutral_task_cue": "~?",
        "demonstrations_per_case": DEMONSTRATIONS,
        "selection_query_never_trained_as_any_rule": True,
        "selection_query_never_shown_in_any_demonstration": True,
        "symbolic_five_rule_oracle_correct": oracle_correct,
        "symbolic_five_rule_oracle_total": len(all_selection),
        "symbolic_five_rule_oracle_accuracy":
            oracle_correct / len(all_selection),
        "frozen_rule_library_required_by_oracle": True,
        "train_prompt_target_sha256": fingerprint("|".join(
            row["prompt"] + row["target"] for row in all_train)),
        "selection_prompt_target_sha256": fingerprint("|".join(
            row["prompt"] + row["target"] for row in all_selection)),
        "warning": (
            "Task cue removed, but source operation is selected from a known "
            "five-rule family and untrained symbolic candidate elimination "
            "already solves this benchmark. A separately preregistered "
            "out-of-library rule test is needed to study novel-rule acquisition."
        ),
    }


def main() -> None:
    print(json.dumps(audit(), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
