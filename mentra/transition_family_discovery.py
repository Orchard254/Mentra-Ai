"""Bounded, hypothesis-limited discovery of finite transition families.

A teacher query returns the COMPLETE outgoing-neighbor set for one state.
Candidate families are simple directed cycles, directed paths and rooted
branching trees. These families are supplied as a structural prior: success
must not be described as autonomous general rule learning.

This module does not assume that an unknown system is cyclic, and refuses to
classify it when the supplied observations remain ambiguous or contradicted.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from typing import Callable, Iterable, Literal, Sequence

Family = Literal['cycle', 'path', 'branching']
Outgoing = tuple[tuple[int, ...], ...]


class OutOfFamilyEvidence(ValueError):
    """Observations contradict every permitted model."""


@dataclass(frozen=True)
class Hypothesis:
    family: Family
    outgoing: Outgoing


@dataclass(frozen=True)
class Discovery:
    observed: tuple[tuple[int, tuple[int, ...]], ...]
    possible_families: tuple[str, ...]
    candidate_count: int
    identified_family: str | None
    exact_outgoing: Outgoing | None
    universe_size: int


@dataclass(frozen=True)
class QueryResult:
    discovery: Discovery
    queried_states: tuple[int, ...]
    first_family_identified_after: int | None
    first_exact_identified_after: int | None
    queries_used: int
    # Numbers of candidate models left after 0,1,... queries.
    candidate_history: tuple[int, ...]


def _validate_n(n_states: int) -> None:
    # n=7 creates >100K candidate rooted trees; keep local CPU use bounded.
    if type(n_states) is not int or not 3 <= n_states <= 6:
        raise ValueError('STATE_COUNT_OUTSIDE_BOUNDED_EXPERIMENT')


def _outgoing_from_edges(n: int, edges: Iterable[tuple[int, int]]) -> Outgoing:
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        neighbors[u].append(v)
    return tuple(tuple(sorted(xs)) for xs in neighbors)


def _trees_from_prufer(n: int):
    """Exhaust all labelled undirected trees using Prufer sequences."""
    for code in product(range(n), repeat=n - 2):
        degree = [1] * n
        for vertex in code:
            degree[vertex] += 1
        edges = []
        for vertex in code:
            leaf = next(i for i, d in enumerate(degree) if d == 1)
            edges.append((leaf, vertex))
            degree[leaf] -= 1
            degree[vertex] -= 1
        left = [i for i, d in enumerate(degree) if d == 1]
        edges.append((left[0], left[1]))
        yield edges


@lru_cache(maxsize=4)
def hypothesis_space(n_states: int = 5) -> tuple[Hypothesis, ...]:
    """Enumerate every labelled cycle, path and outward-rooted branching tree.

    A rooted tree with no branching is a path, and is not double-counted.
    """
    _validate_n(n_states)
    n = n_states
    models = []
    for tail in permutations(range(1, n)):
        cycle = (0,) + tail
        edges = [(cycle[i], cycle[(i + 1) % n]) for i in range(n)]
        models.append(Hypothesis('cycle', _outgoing_from_edges(n, edges)))
    # Rooted trees include all directed paths exactly once; classify each
    # according to its outgoing degree profile rather than duplicating paths.
    for undirected in _trees_from_prufer(n):
        adjacency: list[list[int]] = [[] for _ in range(n)]
        for u, v in undirected:
            adjacency[u].append(v)
            adjacency[v].append(u)
        for root in range(n):
            visited = {root}
            queue = [root]
            directed = []
            for node in queue:
                for child in adjacency[node]:
                    if child not in visited:
                        visited.add(child)
                        queue.append(child)
                        directed.append((node, child))
            assert len(visited) == n
            outgoing = _outgoing_from_edges(n, directed)
            family: Family = 'branching' if max(map(len, outgoing)) >= 2 else 'path'
            models.append(Hypothesis(family, outgoing))
    assert len(models) == len({m.outgoing for m in models})
    return tuple(models)


def _validate_observations(observations: Iterable[tuple[int, Iterable[int]]], n: int):
    seen: dict[int, tuple[int, ...]] = {}
    for item in observations:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError('INVALID_OBSERVATION')
        state, successors = item
        if type(state) is not int or not 0 <= state < n:
            raise ValueError('INVALID_QUERY_STATE')
        if not isinstance(successors, (tuple, list, set, frozenset)):
            raise ValueError('INVALID_OUTGOING_SET')
        if any(type(v) is not int or not 0 <= v < n for v in successors):
            raise ValueError('INVALID_OUTGOING_SET')
        if len(successors) != len(set(successors)):
            raise ValueError('DUPLICATE_DESTINATION_IN_QUERY')
        answer = tuple(sorted(successors))
        if state in seen and seen[state] != answer:
            raise OutOfFamilyEvidence('CONFLICTING_QUERY_ANSWERS')
        seen[state] = answer
    return tuple(sorted(seen.items()))


def _filter_candidates(observed, space):
    return tuple(m for m in space if all(m.outgoing[s] == dst for s, dst in observed))


def _summarize(observed, candidates, universe_size):
    if not candidates:
        raise OutOfFamilyEvidence('NO_CONSISTENT_TRANSITION_FAMILY')
    families = tuple(sorted({m.family for m in candidates}))
    return Discovery(
        observed=observed,
        possible_families=families,
        candidate_count=len(candidates),
        identified_family=families[0] if len(families) == 1 else None,
        exact_outgoing=candidates[0].outgoing if len(candidates) == 1 else None,
        universe_size=universe_size,
    )


def diagnose_transitions(observations: Iterable[tuple[int, Iterable[int]]], n_states: int = 5) -> Discovery:
    """Return candidate uncertainty without guessing a family or missing edge."""
    space = hypothesis_space(n_states)
    observed = _validate_observations(observations, n_states)
    return _summarize(observed, _filter_candidates(observed, space), len(space))


def _choose_next_state(candidates, unqueried: Sequence[int], strategy: str):
    if strategy == 'fixed':
        return unqueried[0]
    if strategy != 'adaptive':
        raise ValueError('UNKNOWN_QUERY_STRATEGY')
    # Minimize maximum surviving candidates (worst case), then the expected
    # candidate count under a UNIFORM prior on currently consistent models.
    # This adaptivity is mathematical hypothesis selection, not a learned policy.
    def score(state):
        sizes = Counter(m.outgoing[state] for m in candidates).values()
        sizes = tuple(sizes)
        return (max(sizes), sum(k * k for k in sizes), state)
    return min(unqueried, key=score)


def discover_with_queries(
    oracle: Callable[[int], Iterable[int]],
    n_states: int = 5,
    strategy: str = 'adaptive',
    budget: int | None = None,
    query_order: Sequence[int] | None = None,
    stop_at: Literal['family', 'exact'] = 'exact',
) -> QueryResult:
    """Query complete outgoing sets; halt at identification or given budget.

    A remaining ambiguous family is recorded, never silently promoted to a
    guessed result. Queries in both strategies use exactly the same oracle.
    """
    space = hypothesis_space(n_states)
    if strategy not in ('adaptive', 'fixed') or stop_at not in ('family', 'exact'):
        raise ValueError('INVALID_DISCOVERY_POLICY')
    if budget is None:
        budget = n_states
    if type(budget) is not int or not 0 <= budget <= n_states:
        raise ValueError('INVALID_BUDGET')
    if query_order is None:
        order = tuple(range(n_states))
    else:
        order = tuple(query_order)
        if len(order) != n_states or any(type(v) is not int for v in order) or sorted(order) != list(range(n_states)):
            raise ValueError('INVALID_QUERY_ORDER')
    candidates = space
    observed = ()
    history = [len(space)]
    queried = []
    first_family = None
    first_exact = None
    for _ in range(budget):
        state = _choose_next_state(candidates, [v for v in order if v not in queried], strategy)
        answer = oracle(state)
        observed = _validate_observations((*observed, (state, answer)), n_states)
        queried.append(state)
        candidates = _filter_candidates(observed, candidates)
        result = _summarize(observed, candidates, len(space))
        history.append(len(candidates))
        if result.identified_family is not None and first_family is None:
            first_family = len(queried)
        if result.exact_outgoing is not None and first_exact is None:
            first_exact = len(queried)
        if (stop_at == 'family' and first_family is not None) or first_exact is not None:
            break
    result = _summarize(observed, candidates, len(space))
    return QueryResult(result, tuple(queried), first_family, first_exact, len(queried), tuple(history))
