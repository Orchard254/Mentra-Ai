"""Synthetic observable affordances for a bounded concept-induction experiment.

The learner NEVER imports this module: task answers are held here for the
teacher/evaluator only. This is an artificial Boolean world, not real-world
perception or semantic grounding. No named object identity is used as a feature.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import product

FEATURES = (
    "has_cavity", "watertight", "has_opening", "absorbent", "flexible", "damaged"
)


@dataclass(frozen=True)
class WorldConcept:
    name: str
    positive_features: tuple[str, ...]
    negative_features: tuple[str, ...]

    def outcome(self, x: tuple[bool, ...]) -> bool:
        from mentra.concept_beliefs import _check_features
        _check_features(x, len(FEATURES))
        return (all(x[FEATURES.index(n)] for n in self.positive_features) and
                all(not x[FEATURES.index(n)] for n in self.negative_features))


WORLDS = (
    WorldConcept("can_hold_liquid", ("has_cavity", "watertight"), ("damaged",)),
    WorldConcept("can_absorb_liquid", ("absorbent",), ("watertight",)),
    WorldConcept("can_pour_liquid", ("has_cavity", "watertight", "has_opening"), ()),
    WorldConcept("can_fold", ("flexible",), ("damaged",)),
)


def _rank(concept: WorldConcept, vector: tuple[bool, ...]) -> str:
    bits = "".join("1" if b else "0" for b in vector)
    return sha256(f"MENTRA_CONCEPT_V1|{concept.name}|{bits}".encode()).hexdigest()


def split_world(world: WorldConcept) -> tuple[tuple[tuple[bool, ...], ...],
                                              tuple[tuple[bool, ...], ...]]:
    """Stratified synthetic teacher examples, with no train/test overlap.

    Split decisions use world labels in the teacher only, never in the learner.
    The final evaluation has positive counterexamples, not just negatives.
    """
    if world not in WORLDS:
        raise ValueError("UNREGISTERED_WORLD")
    universe = tuple(product((False, True), repeat=len(FEATURES)))
    positives = sorted((x for x in universe if world.outcome(x)), key=lambda x: _rank(world,x))
    negatives = sorted((x for x in universe if not world.outcome(x)), key=lambda x: _rank(world,x))
    n_test_pos = len(positives) // 2
    n_test_neg = 24 - n_test_pos
    test = tuple(positives[:n_test_pos] + negatives[:n_test_neg])
    train = tuple(positives[n_test_pos:] + negatives[n_test_neg:])
    if len(test)!=24 or len(train)!=40 or set(train)&set(test):
        raise AssertionError("INVALID_WORLD_SPLIT")
    # Training order is independent of input enumeration and of the outcome.
    return (tuple(sorted(train,key=lambda x:_rank(world,x))),
            tuple(sorted(test,key=lambda x:_rank(world,x))))
