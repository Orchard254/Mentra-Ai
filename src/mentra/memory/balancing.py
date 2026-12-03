"""Counterbalancing helpers for generated relation data (research-only; no model/data access).

Produce deterministic counterbalanced SAME/DIFFERENT pairs: balanced outcomes, balanced
left/right symbol assignment, no identity / symbol-frequency / ordering / template shortcut.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

SAME = "SAME"

AttributeOf = Callable[[str], object]
TransformOf = Callable[[object], object]


def balanced_attribute_pairs(attributes: Sequence[str], count: int) -> list[tuple[str, str]]:
    """Counterbalanced attribute pairs; half SAME half DIFFERENT; balanced symbols; no ordering shortcut."""
    if type(count) is not int or count < 0:
        raise ValueError("count must be a non-negative integer")
    n = len(attributes)
    if n < 1:
        raise ValueError("need at least one attribute")
    pairs: list[tuple[str, str]] = []
    same = different = 0
    for i in range(count):
        a = attributes[i % n]
        if same <= different:
            pairs.append((a, a))
            same += 1
        else:
            shift = 1 + (different % (n - 1)) if n > 1 else 1
            b = attributes[(i % n + shift) % n]
            if b == a:
                b = attributes[(i % n + 1) % n]
            pairs.append((a, b))
            different += 1
    # ordering counterbalance: swap operands on alternating DIFFERENT pairs (label-preserving for S3)
    out: list[tuple[str, str]] = []
    diff_seen = 0
    for x, y in pairs:
        if x != y:
            out.append((y, x) if diff_seen % 2 == 1 else (x, y))
            diff_seen += 1
        else:
            out.append((x, y))
    return out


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
