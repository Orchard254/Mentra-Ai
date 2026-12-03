"""Pair-generation helpers for synthetic relation data (research-only; no model/data access).

Produce deterministic, unique SAME/DIFFERENT pairs with outcome balance and spread left/right
symbol exposure. Pair generation alone does not prove that ordering or frequency shortcuts are absent;
those are separately measured on the task-specific evaluation distribution.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

SAME = "SAME"

AttributeOf = Callable[[str], object]
TransformOf = Callable[[object], object]


def balanced_attribute_pairs(attributes: Sequence[str], count: int, *,
                             exclude: Sequence[tuple[str, str]] = ()) -> list[tuple[str, str]]:
    """Return unique, outcome-balanced ordered pairs, excluding previously used inputs.

    Selection is deterministic and greedily spreads left/right symbol exposure. Previously
    used pairs contribute to exposure counts, helping held-out pairs reuse familiar symbols
    without repeating the same relation input.
    """
    if type(count) is not int or count < 0:
        raise ValueError("count must be a non-negative integer")
    values = tuple(dict.fromkeys(attributes))
    if not values:
        raise ValueError("need at least one attribute")
    excluded = set(exclude)
    same_candidates = [(a, a) for a in values if (a, a) not in excluded]
    diff_candidates = [(a, b) for a in values for b in values if a != b and (a, b) not in excluded]
    same_count = (count + 1) // 2
    diff_count = count // 2

    def choose(candidates: list[tuple[str, str]], needed: int,
               history: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
        if len(candidates) < needed:
            raise ValueError(
                f"not enough unique relation pairs: need {needed}, have {len(candidates)}"
            )
        remaining = set(candidates)
        left_counts: dict[str, int] = {}
        right_counts: dict[str, int] = {}
        for x, y in history:
            left_counts[x] = left_counts.get(x, 0) + 1
            right_counts[y] = right_counts.get(y, 0) + 1
        chosen: list[tuple[str, str]] = []
        for _ in range(needed):
            pair = min(
                remaining,
                key=lambda p: (
                    max(left_counts.get(p[0], 0), right_counts.get(p[1], 0)),
                    left_counts.get(p[0], 0) + right_counts.get(p[1], 0),
                    abs(left_counts.get(p[0], 0) - right_counts.get(p[1], 0)),
                    p,
                ),
            )
            remaining.remove(pair)
            chosen.append(pair)
            left_counts[pair[0]] = left_counts.get(pair[0], 0) + 1
            right_counts[pair[1]] = right_counts.get(pair[1], 0) + 1
        return chosen

    same_pairs = choose(same_candidates, same_count, tuple(excluded))
    diff_pairs = choose(diff_candidates, diff_count, tuple(excluded) + tuple(same_pairs))
    pairs: list[tuple[str, str]] = []
    for i in range(max(same_count, diff_count)):
        if i < same_count:
            pairs.append(same_pairs[i])
        if i < diff_count:
            pairs.append(diff_pairs[i])
    return pairs


def _entity_with_attribute(known: Sequence[str], attribute_of: AttributeOf, attr: object, exclude: str | None) -> str | None:
    for ent in known:
        if ent != exclude and attribute_of(ent) == attr:
            return ent
    return None


def balanced_composition_pairs(known: Sequence[str], count: int, *, attribute_of: AttributeOf,
                               transform_of: TransformOf) -> list[tuple[str, str]]:
    """Counterbalanced composition pairs; half SAME half DIFFERENT; balanced identity/attribute/transformation; ordering audited.

    SAME: attribute(y) == transform(attribute(x)). DIFFERENT: distinct identity AND attribute(y) != transform(attribute(x)).
    """
    if type(count) is not int or count < 0:
        raise ValueError("count must be a non-negative integer")
    if not known:
        raise ValueError("composition needs known identities")
    known_sorted = sorted(known)
    n = len(known_sorted)
    same_pool: list[tuple[str, str]] = []
    diff_pool: list[tuple[str, str]] = []
    for k in range(n):
        x = known_sorted[k]
        tx = transform_of(attribute_of(x))
        same_y = _entity_with_attribute(known_sorted, attribute_of, tx, x)
        if same_y is not None:
            same_pool.append((x, same_y))
        diff_candidates = [e for e in known_sorted if e != x and attribute_of(e) != tx]
        if diff_candidates:
            ordered = [e for e in diff_candidates if e != same_y] or diff_candidates
            diff_pool.append((x, ordered[k % len(ordered)]))
    same_count = count // 2
    diff_count = count - same_count
    pairs: list[tuple[str, str]] = []
    for i in range(max(same_count, diff_count)):
        if i < same_count and same_pool:
            pairs.append(sorted(set(same_pool))[i % len(set(same_pool))])
        if i < diff_count and diff_pool:
            pairs.append(sorted(set(diff_pool))[i % len(set(diff_pool))])
    return pairs[:count]
