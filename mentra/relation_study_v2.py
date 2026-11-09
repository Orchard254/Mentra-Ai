"""Leak-resistant prospective *data* preflight for unseen relational laws.

Read-only study construction, NOT an authorized training/evaluation pipeline.
No PyTorch, models, optimizers, or secret sealed terminal evaluations.

The V1 exploratory probe derived query position and demonstration order from
hidden rule coefficients (u, v, c), a possible input-layout side channel.
This V2 uses public geometry IDs only, independent of the hidden law.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import product

from mentra.shared_relation_inducer import Example, Relation, deterministic_episode, infer_relation

STUDY = "MENTRA_RELATION_STUDY_V2_LEAK_RESISTANT"
MODULUS = 12
KNOWN_PAIRS = frozenset(((1, 1), (1, 11), (1, 2), (2, 1)))
TRAIN_GEOMETRIES = ("g0", "g1", "g2", "g3")
SELECTION_GEOMETRIES = ("g0", "g1", "h0", "h1")
DEMONSTRATION_COUNTS = (3, 6)


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Split:
    train: tuple[tuple[int, int], ...]
    selection: tuple[tuple[int, int], ...]
    public_reserved: tuple[tuple[int, int], ...]


def split() -> Split:
    universe = set(product(range(MODULUS), repeat=2))
    ranked = sorted(universe - KNOWN_PAIRS, key=lambda pair: (
        _digest(f"{STUDY}|law-pair|{pair[0]}|{pair[1]}"), pair))
    obj = Split(tuple(ranked[36:]) + tuple(sorted(KNOWN_PAIRS)),
                tuple(ranked[:16]), tuple(ranked[16:36]))
    if (len(obj.train), len(obj.selection), len(obj.public_reserved)) != (108, 16, 20):
        raise AssertionError("SPLIT_SIZE_CHANGED")
    a, b, c = (set(obj.train), set(obj.selection), set(obj.public_reserved))
    if (a & b) or (a & c) or (b & c) or not KNOWN_PAIRS.issubset(a):
        raise AssertionError("COEFFICIENT_HOLDOUT_LEAK")
    return obj


@dataclass(frozen=True)
class Case:
    """Audit-only metadata must not be passed as a model feature."""
    phase: str
    coefficients: tuple[int, int, int]
    geometry_id: str
    demonstrations: tuple[Example, ...]
    query: tuple[int, int]
    answer: int

    def learner_payload(self) -> dict:
        """Strict allowlist; no law coefficients, phase or geometry ID."""
        return {
            "demonstrations": tuple((row.a, row.b, row.answer)
                                    for row in self.demonstrations),
            "query": self.query,
            "target": self.answer,
        }


def make_case(phase: str, coefficients: tuple[int, int, int],
              geometry_id: str, demonstration_count: int) -> Case:
    if phase not in ("train", "selection"):
        raise PermissionError("RESERVED_OR_UNREGISTERED_PHASE_FORBIDDEN")
    if type(coefficients) is not tuple or len(coefficients) != 3:
        raise ValueError("INVALID_COEFFICIENT_TUPLE")
    u, v, c = coefficients
    law = Relation(u, v, c)
    if any(type(x) is not int or not 0 <= x < MODULUS for x in coefficients):
        raise ValueError("INVALID_COEFFICIENT_VALUE")
    subsplit = split()
    if (u, v) not in (subsplit.train if phase == "train" else subsplit.selection):
        raise PermissionError("RULE_PAIR_OUTSIDE_PHASE")
    allowed_geometries = (TRAIN_GEOMETRIES if phase == "train"
                          else SELECTION_GEOMETRIES)
    if geometry_id not in allowed_geometries:
        raise ValueError("UNREGISTERED_GEOMETRY")
    if demonstration_count not in DEMONSTRATION_COUNTS:
        raise ValueError("UNREGISTERED_DEMONSTRATION_COUNT")
    # No coefficient, rule ID, phase, label or target participates in this seed.
    geometry_seed = f"{STUDY}|geometry|{geometry_id}|n{demonstration_count}"
    demonstrations, query, answer = deterministic_episode(
        law, geometry_seed, demonstration_count=demonstration_count)
    if infer_relation(demonstrations) != law or answer != law.predict(*query):
        raise AssertionError("RELATION_EPISODE_INCONSISTENT")
    return Case(phase, coefficients, geometry_id,
                demonstrations, query, answer)


def audit() -> dict:
    subsplit = split()
    geometry_reference = {}
    cases_count = {}
    copied_correct = {}
    # No public_reserved cases are constructed, let alone scored.
    for phase, pairs, geom_ids in (
        ("train", subsplit.train, TRAIN_GEOMETRIES),
        ("selection", subsplit.selection, SELECTION_GEOMETRIES)
    ):
        n = 0
        copied = 0
        for u, v in pairs:
            for c in range(MODULUS):
                for geometry_id in geom_ids:
                    for count in DEMONSTRATION_COUNTS:
                        case = make_case(phase, (u, v, c), geometry_id, count)
                        geometry = (tuple((row.a, row.b) for row in case.demonstrations),
                                    case.query)
                        ref_key = (geometry_id, count)
                        reference = geometry_reference.setdefault(ref_key, geometry)
                        if reference != geometry:
                            raise AssertionError("HIDDEN_LAW_ENCODED_IN_INPUT_GEOMETRY")
                        if case.query in geometry[0] or len(set(geometry[0])) != count:
                            raise AssertionError("QUERY_DEMONSTRATION_LEAK")
                        payload = case.learner_payload()
                        if set(payload) != {"demonstrations", "query", "target"}:
                            raise AssertionError("LAW_METADATA_EXPOSED_TO_LEARNER")
                        if not 3 <= len(case.demonstrations) <= 6:
                            raise AssertionError("WRONG_NUMBER_OF_EXAMPLES")
                        copied += int(case.answer == case.demonstrations[-1].answer)
                        n += 1
        cases_count[phase] = n
        copied_correct[phase] = copied
    if cases_count != {"train": 10368, "selection": 1536}:
        raise AssertionError("SAMPLE_COUNT_CHANGED")
    return {
        "study": STUDY,
        "status": "READ_ONLY_GEOMETRY_AND_SPLIT_PREFLIGHT",
        "optimizer_steps": 0,
        "training_authorized": False,
        "model_initialized": False,
        "reserved_terminal_is_secret": False,
        "public_reserved_rule_pairs_count_only": len(subsplit.public_reserved),
        "train_rule_pairs": len(subsplit.train),
        "selection_rule_pairs": len(subsplit.selection),
        "candidate_rules": MODULUS ** 3,
        "cases": cases_count,
        "last_demonstration_copy_correct": copied_correct,
        "source_law_independent_geometries": True,
        "geometries": len(geometry_reference),
        "learner_features": ["demonstrations", "query"],
        "selection_uses_novel_layouts": True,
    }


def require_training_authorization(*_args, **_kwargs):
    """Guard not bypassable with merely a string or env variable."""
    raise PermissionError("RELATION_STUDY_V2_TRAINING_NOT_AUTHORIZED")


if __name__ == "__main__":
    import json
    print(json.dumps(audit(), indent=2, sort_keys=True))
