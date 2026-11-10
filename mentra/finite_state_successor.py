"""Infer and query a finite successor cycle from teacher-provided transitions.

Development research utility. The *single-cycle permutation* hypothesis is an
explicit prior, NOT an independently learned algebraic law. No target-task
labels or neural training are used by this module.
"""
from __future__ import annotations

from itertools import permutations
from typing import Callable, Iterable, Sequence


class InsufficientTransitionEvidence(ValueError):
    """More than one successor cycle remains compatible with observations."""


class InconsistentTransitionEvidence(ValueError):
    """The observations cannot describe the stipulated single cycle."""


def _is_cycle(mapping: Sequence[int]) -> bool:
    n = len(mapping)
    seen: set[int] = set()
    current = 0
    for _ in range(n):
        if current in seen or not 0 <= current < n:
            return False
        seen.add(current)
        current = mapping[current]
    return current == 0 and len(seen) == n


def infer_unique_successor(
    observations: Iterable[tuple[int, int]], n_states: int = 8
) -> tuple[int, ...]:
    """Return the unique n-cycle, or refuse ambiguous/contradictory evidence.

    There are at most two unknown outgoing edges before uniqueness is tested.
    This guard keeps inference bounded and makes an incomplete teacher budget
    an explicit refusal, rather than an arbitrary guess.
    """
    if type(n_states) is not int or n_states < 3:
        raise ValueError("INVALID_STATE_COUNT")
    mapping = [-1] * n_states
    destination_owner: dict[int, int] = {}
    for item in observations:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("INVALID_TRANSITION")
        src, dst = item
        if type(src) is not int or type(dst) is not int or not (0 <= src < n_states and 0 <= dst < n_states):
            raise ValueError("INVALID_TRANSITION")
        if mapping[src] != -1:
            if mapping[src] != dst:
                raise InconsistentTransitionEvidence("CONTRADICTORY_SOURCE")
            continue
        if dst in destination_owner:
            raise InconsistentTransitionEvidence("DUPLICATE_DESTINATION")
        mapping[src] = dst
        destination_owner[dst] = src
    unknown_sources = [i for i, v in enumerate(mapping) if v == -1]
    unknown_destinations = [i for i in range(n_states) if i not in destination_owner]
    if len(unknown_sources) > 2:
        raise InsufficientTransitionEvidence("CYCLE_NOT_IDENTIFIED")
    solutions: list[tuple[int, ...]] = []
    for destinations in permutations(unknown_destinations):
        candidate = mapping.copy()
        for src, dst in zip(unknown_sources, destinations):
            candidate[src] = dst
        if _is_cycle(candidate):
            solutions.append(tuple(candidate))
    if not solutions:
        raise InconsistentTransitionEvidence("NO_VALID_SINGLE_CYCLE")
    if len(solutions) != 1:
        raise InsufficientTransitionEvidence("CYCLE_NOT_IDENTIFIED")
    return solutions[0]


def learn_successor_from_queries(
    oracle: Callable[[int], int],
    query_order: Sequence[int],
    n_states: int = 8,
    budget: int | None = None,
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    """Stop querying as soon as evidence uniquely determines a successor.

    The oracle supplies privileged successor labels. Query order is provided
    externally; this code makes no claim of optimal information-gain queries.
    """
    if type(n_states) is not int or n_states < 3:
        raise ValueError("INVALID_STATE_COUNT")
    if len(query_order) != n_states or sorted(query_order) != list(range(n_states)):
        raise ValueError("INVALID_QUERY_ORDER")
    if budget is None:
        budget = n_states
    if type(budget) is not int or not 0 <= budget <= n_states:
        raise ValueError("INVALID_BUDGET")
    observations: list[tuple[int, int]] = []
    for src in query_order[:budget]:
        dst = oracle(src)
        observations.append((src, dst))
        try:
            solution = infer_unique_successor(observations, n_states=n_states)
        except InsufficientTransitionEvidence:
            continue
        return solution, tuple(observations)
    raise InsufficientTransitionEvidence("TEACHER_BUDGET_EXHAUSTED")
