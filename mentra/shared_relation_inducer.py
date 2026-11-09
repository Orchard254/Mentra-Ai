"""Stateless shared affine-relationship inducer (symbolic oracle, NOT neural AI).

Research-only, pure standard-library implementation. It learns a *temporary*
relationship from examples in the current prompt. It keeps no task-specific
weights, cache, optimizer, or data across calls. This is a strong algorithmic
reference for a future trainable relational learner, NOT an implementation of
Mentra's proposed learned representation mechanism or Foundation V1 baseline.

For triples ((a,b), y) where y = (u*a + v*b + c) mod m, infer the unique
(u,v,c) whenever an invertible 3x3 design submatrix exists in Z/mZ. Refuse
to guess if the examples do not uniquely determine coefficients under this
sufficient criterion; reject contradictory extra demonstrations.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product
from math import gcd
from random import Random
from typing import Sequence


class InductionError(ValueError):
    """Base class for invalid or insufficient relational evidence."""


class AmbiguousRelationError(InductionError):
    """There is no invertible demonstration triple; inference is refused."""


class InconsistentRelationError(InductionError):
    """At least one demonstration contradicts the inferred law."""


@dataclass(frozen=True)
class Example:
    a: int
    b: int
    answer: int


@dataclass(frozen=True)
class Relation:
    u: int
    v: int
    c: int
    modulus: int = 12

    def predict(self, a: int, b: int) -> int:
        _check_modulus(self.modulus)
        _check_residue(a, self.modulus)
        _check_residue(b, self.modulus)
        return (self.u * a + self.v * b + self.c) % self.modulus


def _check_modulus(modulus: int) -> None:
    if type(modulus) is not int or not 2 <= modulus <= 256:
        raise ValueError("MODULUS_OUT_OF_SUPPORTED_RANGE")


def _check_residue(value: int, modulus: int) -> None:
    if type(value) is not int or not 0 <= value < modulus:
        raise ValueError("VALUE_OUTSIDE_MODULAR_DOMAIN")


def _det3(rows: Sequence[Sequence[int]]) -> int:
    if len(rows) != 3 or any(len(row) != 3 for row in rows):
        raise ValueError("EXPECTED_THREE_BY_THREE_MATRIX")
    a, b, c = rows[0]
    d, e, f = rows[1]
    g, h, i = rows[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def invertible_triple(demos: Sequence[Example], modulus: int = 12) -> bool:
    """The input triples fix an exact, unique (u,v,c) over Z/modulus."""
    _check_modulus(modulus)
    if len(demos) != 3:
        raise ValueError("REQUIRES_EXACTLY_THREE_EXAMPLES")
    for row in demos:
        if not isinstance(row, Example):
            raise TypeError("EXPECTED_RELATIONAL_EXAMPLE")
        for value in (row.a, row.b, row.answer):
            _check_residue(value, modulus)
    return gcd(_det3([[row.a, row.b, 1] for row in demos]), modulus) == 1


def infer_relation(demos: Sequence[Example], modulus: int = 12) -> Relation:
    """No parameter updates, task identifiers, task memory, or model calls.

    Find the first invertible triple. A failing triple does not prove that a
    larger modular system is non-identifiable; this implementation is a
    *sufficient-condition* inducer, not a full Z/mZ equation solver.
    """
    _check_modulus(modulus)
    if len(demos) < 3:
        raise AmbiguousRelationError("TOO_FEW_DEMONSTRATIONS")
    for row in demos:
        if not isinstance(row, Example):
            raise TypeError("EXPECTED_RELATIONAL_EXAMPLE")
        for value in (row.a, row.b, row.answer):
            _check_residue(value, modulus)
    for triple in combinations(demos, 3):
        matrix = [[row.a, row.b, 1] for row in triple]
        determinant = _det3(matrix)
        if gcd(determinant, modulus) != 1:
            continue
        inverse = pow(determinant % modulus, -1, modulus)
        outputs = [row.answer for row in triple]
        coeffs = []
        for col in range(3):
            replaced = [row[:] for row in matrix]
            for i in range(3):
                replaced[i][col] = outputs[i]
            coeffs.append((_det3(replaced) * inverse) % modulus)
        inferred = Relation(*coeffs, modulus=modulus)
        if any(inferred.predict(row.a, row.b) != row.answer for row in demos):
            raise InconsistentRelationError("CONTRADICTORY_DEMONSTRATION")
        return inferred
    raise AmbiguousRelationError("NO_INVERTIBLE_DEMONSTRATION_TRIPLE")


def deterministic_episode(
    law: Relation,
    case_id: str,
    *,
    demonstration_count: int = 3,
    reserved_queries: Sequence[tuple[int, int]] = (),
) -> tuple[tuple[Example, ...], tuple[int, int], int]:
    """Build varied, identifiable examples without fixed basis anchor inputs.

    Select one randomizable invertible triple, then extra examples and a
    separate query. The case_id is a *design seed*, not a secret test seal.
    No training/evaluation split is certified by this helper; callers must
    prove source-law and target-query separation independently.
    """
    _check_modulus(law.modulus)
    for val in (law.u, law.v, law.c):
        _check_residue(val, law.modulus)
    if type(case_id) is not str or not case_id:
        raise ValueError("INVALID_CASE_IDENTIFIER")
    if type(demonstration_count) is not int or not 3 <= demonstration_count <= 6:
        raise ValueError("INVALID_DEMONSTRATION_COUNT")
    reserved = set(reserved_queries)
    for pair in reserved:
        if (not isinstance(pair, tuple) or len(pair) != 2):
            raise ValueError("INVALID_RESERVED_QUERY")
        for value in pair:
            _check_residue(value, law.modulus)
    # The example positions must not identify the hidden rule. Only the
    # observed target values may differ between laws for the same case_id.
    raw = f"MENTRA_SHARED_RELATION_V1|{law.modulus}|{case_id}"
    rng = Random(int(sha256(raw.encode('utf-8')).hexdigest(), 16))
    states = list(product(range(law.modulus), repeat=2))
    rng.shuffle(states)
    # Exclude withheld states from BOTH demos and queries, not just queries.
    states = [pair for pair in states if pair not in reserved]
    if len(states) <= demonstration_count:
        raise ValueError("INSUFFICIENT_NONRESERVED_STATES")
    chosen = None
    # Scan incrementally for an invertible triple. This is deterministic and
    # bounded; no probabilistic assumption about a particular seed is needed.
    for a, b, c in combinations(states[:min(18, len(states))], 3):
        triplet = tuple(Example(x, y, law.predict(x, y)) for x, y in (a, b, c))
        if invertible_triple(triplet, law.modulus):
            chosen = [a, b, c]
            break
    if chosen is None:
        # A fixed-basis fallback would reintroduce the shortcut we are testing.
        raise AmbiguousRelationError("NO_INVERTIBLE_RANDOMIZED_TRIPLE")
    for pair in states:
        if len(chosen) >= demonstration_count:
            break
        if pair not in chosen:
            chosen.append(pair)
    if len(chosen) != demonstration_count:
        raise AssertionError("INSUFFICIENT_DEMONSTRATIONS")
    demos = tuple(Example(x, y, law.predict(x, y)) for x, y in chosen)
    if infer_relation(demos, law.modulus) != law:
        raise AssertionError("EPISODE_COEFFICIENT_RECOVERY_FAILED")
    query = next((pair for pair in states if pair not in chosen), None)
    if query is None:
        raise ValueError("NO_AVAILABLE_QUERY")
    return demos, query, law.predict(*query)


def encode_episode(
    demonstrations: Sequence[Example], query: tuple[int, int], modulus: int = 12
) -> str:
    """Neutral-cue Mentra-style byte prompt, without a task-ID or rule-ID."""
    _check_modulus(modulus)
    if modulus != 12:
        raise ValueError("BYTE_ALPHABET_FOR_THIS_PROBE_REQUIRES_MODULUS_12")
    if not isinstance(query, tuple) or len(query) != 2:
        raise ValueError("INVALID_QUERY_PAIR")
    for x in query:
        _check_residue(x, modulus)
    if not 3 <= len(demonstrations) <= 6:
        raise ValueError("INVALID_DEMONSTRATION_COUNT")
    seen_pairs = [(row.a, row.b) for row in demonstrations]
    if len(set(seen_pairs)) != len(seen_pairs):
        raise ValueError("DUPLICATED_DEMONSTRATION_PAIR")
    if query in seen_pairs:
        raise ValueError("QUERY_ALREADY_DEMONSTRATED")
    alphabet = "abcdefghijkl"
    segments = []
    for row in demonstrations:
        for x in (row.a, row.b, row.answer):
            _check_residue(x, modulus)
        segments.append(alphabet[row.a] + alphabet[row.b] + ">" + alphabet[row.answer])
    prompt = "~?|" + "|".join(segments) + "|" + alphabet[query[0]] + alphabet[query[1]] + ">"
    if len(prompt) > 64:
        raise ValueError("PROMPT_EXCEEDS_MENTRA_CONTEXT")
    return prompt
