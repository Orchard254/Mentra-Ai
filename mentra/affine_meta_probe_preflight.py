"""Prospective held-out *rule* (not just input-state) feasibility diagnostic.

Pure standard-library source-data preflight. A family of modular affine maps
f_(u,v,c)(a,b)=(u*a+v*b+c) mod 12 is learned across coefficient pairs.
Novel held-out (u,v) pairs never occur in train, at ANY offset c. Three
anchors (0,0),(1,0),(0,1) identify coefficients exactly, independent of
presentation order, so both novelty and identifiability are testable.

This does NOT train Mentra and has NOT been owner approved as a Foundation
V1 extension. A zero-gradient algebraic program solves all examples, so a
student's success must be interpreted against explicit symbolic baselines.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json

from mentra.architecture_feasibility import read_contract
from mentra.pair_query_probe_preflight import fingerprint

STUDY_ID = "MENTRA_AFFINE_META_RULE_PROBE_V1"
MODULUS = 12
ANCHORS = ((0, 0), (1, 0), (0, 1))
REPLICAS = (0, 1, 2, 3)
ORIGINAL_FAMILY_COEFFICIENT_PAIRS = ((1, 1), (1, 11), (1, 2), (2, 1))


@dataclass(frozen=True)
class CoefficientSplit:
    train: tuple[tuple[int, int], ...]
    selection: tuple[tuple[int, int], ...]
    public_reserved: tuple[tuple[int, int], ...]


def coefficient_split() -> CoefficientSplit:
    """All c offsets of a withheld (u,v) are withheld.

    Public reserved keys are not a truly sealed terminal test. An external
    private split seed is still required before a confirmatory experiment.
    """
    universe = tuple(product(range(MODULUS), repeat=2))
    known = set(ORIGINAL_FAMILY_COEFFICIENT_PAIRS)
    if len(known) != 4:
        raise AssertionError("KNOWN_RULE_PAIR_REGISTRY_INVALID")
    ranked = sorted(
        (pair for pair in universe if pair not in known),
        key=lambda pair: (
            fingerprint(f"{STUDY_ID}|coefficients|{pair[0]}|{pair[1]}"),
            pair
        ))
    selection = tuple(ranked[:16])
    reserved = tuple(ranked[16:36])
    train = tuple(ranked[36:]) + tuple(ORIGINAL_FAMILY_COEFFICIENT_PAIRS)
    if not (len(train), len(selection), len(reserved)) == (108, 16, 20):
        raise AssertionError("COEFFICIENT_SPLIT_SIZES_CHANGED")
    if set(train) & set(selection) or set(train) & set(reserved) or set(selection) & set(reserved):
        raise AssertionError("HELDOUT_COEFFICIENT_PAIR_LEAK")
    if not known.issubset(train):
        raise AssertionError("ORIGINAL_OPERATION_NOT_IN_TRAIN")
    return CoefficientSplit(train, selection, reserved)


def mod_value(u: int, v: int, c: int, a: int, b: int) -> int:
    for value in (u, v, c, a, b):
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < MODULUS:
            raise ValueError("INVALID_MODULAR_VALUE")
    return (u * a + v * b + c) % MODULUS


def infer_coefficients(observations: tuple[tuple[tuple[int, int], int], ...]
                       ) -> tuple[int, int, int]:
    """Three fixed basis observations suffice for exact modular recovery."""
    if len(observations) != 3:
        raise ValueError("REQUIRES_THREE_ANCHORS")
    entries = dict(observations)
    if set(entries) != set(ANCHORS) or len(entries) != 3:
        raise ValueError("WRONG_ANCHOR_SET")
    outputs = tuple(entries[key] for key in ANCHORS)
    if any(not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < MODULUS
           for x in outputs):
        raise ValueError("INVALID_ANCHOR_OUTPUT")
    constant, u_plus_constant, v_plus_constant = outputs
    return ((u_plus_constant - constant) % MODULUS,
            (v_plus_constant - constant) % MODULUS, constant)


def query_pair(u: int, v: int, c: int, replica: int) -> tuple[int, int]:
    if replica not in REPLICAS:
        raise ValueError("INVALID_REPLICA")
    candidates = list(product(range(1, MODULUS), repeat=2))
    # Both inputs are nonzero: no direct anchor output is the requested target.
    # Rank ONCE per law, then take distinct indices. Independent per-replica
    # draws can collide, inflating sample budgets with duplicate prompts.
    ranked = sorted(candidates, key=lambda pair: (
        fingerprint(
            f"{STUDY_ID}|query_rank|{u}|{v}|{c}|{pair[0]}|{pair[1]}"
        ), pair))
    return ranked[replica]


def make_case(u: int, v: int, c: int, replica: int,
              alphabet: str, phase: str, split: CoefficientSplit) -> dict:
    if phase not in ("train", "selection"):
        raise ValueError("NO_PUBLIC_RESERVED_EVALUATION")
    allowed = split.train if phase == "train" else split.selection
    if (u, v) not in allowed:
        raise ValueError("COEFFICIENT_PAIR_NOT_IN_PHASE")
    if alphabet != "abcdefghijkl":
        raise ValueError("ALPHABET_CHANGED")
    q = query_pair(u, v, c, replica)
    anchors = tuple((pair, mod_value(u, v, c, *pair)) for pair in ANCHORS)
    if infer_coefficients(anchors) != (u, v, c):
        raise AssertionError("COEFFICIENT_IDENTIFIABILITY_FAILED")
    ordered = sorted(anchors, key=lambda item: (
        fingerprint(f"{STUDY_ID}|demo_order|{u}|{v}|{c}|{replica}|{item[0]}"),
        item[0]))
    prompt = "~?|" + "|".join(
        alphabet[a] + alphabet[b] + ">" + alphabet[y]
        for (a, b), y in ordered) + "|" + alphabet[q[0]] + alphabet[q[1]] + ">"
    if len(prompt) != 21 or q in ANCHORS:
        raise AssertionError("INPUT_FORMAT_OR_TARGET_LEAK")
    true_output = mod_value(u, v, c, *q)
    return {
        "phase": phase,
        "source_coefficients_for_audit_only": (u, v, c),
        "replica": replica,
        "prompt": prompt,
        "target": alphabet[true_output],
        "query_pair": q,
        "demonstration_pairs": tuple(pair for pair, _ in ordered),
        "demonstrations": tuple(ordered),
        "oracle_coefficients": infer_coefficients(tuple(ordered)),
    }


def audit() -> dict:
    spec = read_contract()
    alphabet = spec["data"]["alphabet"]
    split = coefficient_split()
    nrows = {}
    oracle_correct = {}
    last_demo_copy_correct = {}
    distinct_prompt_hashes = {}
    duplicate_prompts = {}
    prompts_by_phase = {}
    for phase, pairs in (("train", split.train), ("selection", split.selection)):
        count, solved, copy_correct = 0, 0, 0
        prompt_targets = {}
        for u, v in pairs:
            for c in range(MODULUS):
                for replica in REPLICAS:
                    row = make_case(u, v, c, replica, alphabet, phase, split)
                    guess = mod_value(*row["oracle_coefficients"], *row["query_pair"])
                    solved += int(alphabet[guess] == row["target"])
                    last_observed = row["demonstrations"][-1][1]
                    copy_correct += int(alphabet[last_observed] == row["target"])
                    old = prompt_targets.get(row["prompt"])
                    if old is not None and old != row["target"]:
                        raise AssertionError("SAME_PROMPT_CONTRADICTORY_TARGETS")
                    prompt_targets[row["prompt"]] = row["target"]
                    count += 1
        nrows[phase], oracle_correct[phase] = count, solved
        prompts_by_phase[phase] = frozenset(prompt_targets)
        duplicate_prompts[phase] = count - len(prompt_targets)
        if duplicate_prompts[phase]:
            raise AssertionError("DUPLICATE_QUERY_REPLICAS_OR_PROMPTS")
        last_demo_copy_correct[phase] = copy_correct
        distinct_prompt_hashes[phase] = fingerprint("|".join(sorted(prompt_targets)))
    if nrows != {"train": 5184, "selection": 768}:
        raise AssertionError("EXPECTED_AFFINE_ROW_COUNTS")
    if oracle_correct != nrows:
        raise AssertionError("SYMBOLIC_ALGEBRA_ORACLE_FAILURE")
    if prompts_by_phase["train"] & prompts_by_phase["selection"]:
        raise AssertionError("EXACT_PROMPT_OVERLAP_ACROSS_PHASES")
    # Rule-family holdout is independent of the query pair: same raw inputs
    # can occur in training for other rules, but no withheld (u,v,c) rule does.
    source_five_shapes = set(ORIGINAL_FAMILY_COEFFICIENT_PAIRS)
    if source_five_shapes & set(split.selection):
        raise AssertionError("KNOWN_FIVE_RULES_LEAKED_INTO_SELECTION")
    return {
        "study": STUDY_ID,
        "status": "HELDOUT_COEFFICIENT_PAIR_GENERALIZATION_PROBE_FEASIBLE",
        "training_authorized": False,
        "model_initialized": False,
        "optimizer_steps": 0,
        "cryptographically_sealed_terminal": False,
        "modulus": MODULUS,
        "candidate_rule_count": MODULUS ** 3,
        "training_coefficient_pair_count": len(split.train),
        "selection_coefficient_pair_count": len(split.selection),
        "public_reserved_coefficient_pair_count": len(split.public_reserved),
        "training_distinct_rules_with_constant_offsets": len(split.train) * MODULUS,
        "selection_distinct_rules_with_constant_offsets": len(split.selection) * MODULUS,
        "rows": nrows,
        "duplicate_prompts": duplicate_prompts,
        "cross_phase_exact_prompt_overlap": 0,
        "known_original_five_rule_library_selection_coverage": 0,
        "symbolic_basis_oracle_correct": oracle_correct,
        "last_demo_copy_correct": last_demo_copy_correct,
        "example_prompt_positions": 21,
        "neutral_cue": "~?",
        "all_original_five_rule_shapes_in_training": True,
        "selection_rule_shapes_absent_from_all_training": True,
        "public_reserved_not_a_sealed_test": True,
        "prompt_key_hashes": distinct_prompt_hashes,
        "interpretation": (
            "Any learner success here would be on new coefficient-pair "
            "relationships, not merely new inputs to the same five laws. "
            "However, an untrained program using basis differences solves "
            "all cases. Only paired learning/retention/sample-cost controls "
            "could support a learned reusable representation claim."
        ),
    }


def main() -> None:
    print(json.dumps(audit(), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
