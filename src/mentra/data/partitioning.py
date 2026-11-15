"""Reproducible group-before-split helper for authorized dataset preparation."""
from __future__ import annotations

from .lessons import Exercise, PARTITIONS, check_leakage, number
from ..tokenization.bpe import digest


def grouped_split(records: list[dict], *, seed: int,
                  fractions: dict[str, float] | None = None) -> dict:
    """Keep shared sources, templates, generation groups and duplicate prompts together.

    This metadata-based helper cannot certify factual correctness or semantic novelty.
    Dataset authors must design independent combinations and audit the resulting splits.
    """
    if type(seed) is not int:
        raise ValueError("integer partition seed required")
    fractions = fractions or {"train": .6, "diagnostic": .1, "validation": .1,
                              "transfer": .1, "examination": .1}
    if set(fractions) != set(PARTITIONS):
        raise ValueError("declare all five partition fractions")
    for key, value in fractions.items():
        number(value, key, 1e-12, 1)
    if abs(sum(fractions.values()) - 1.) > 1e-9:
        raise ValueError("partition fractions must sum to one")
    parsed = [Exercise.parse(r, "train") for r in records]
    check_leakage(parsed)  # Also rejects duplicate IDs before grouping.
    parent = list(range(len(records)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    seen = {}
    for i, exercise in enumerate(parsed):
        signatures = [(key, getattr(exercise, key)) for key in ("source_group", "template", "generation_group")]
        signatures.append(("problem", "".join(c.casefold() for c in exercise.problem if c.isalnum())))
        for signature in signatures:
            if signature in seen:
                parent[root(i)] = root(seen[signature])
            else:
                seen[signature] = i
    components = {}
    for i, exercise in enumerate(parsed):
        components.setdefault(root(i), []).append(exercise.id)
    if len(components) < len(PARTITIONS):
        raise ValueError("fewer than five independent groups; cannot construct nonempty protected partitions")
    groups = sorted((sorted(ids) for ids in components.values()), key=lambda ids: digest({"seed": seed, "ids": ids}))
    by_id = {r["id"]: r for r in records}
    result = {p: [] for p in PARTITIONS}
    assignments = {}
    for index, ids in enumerate(groups):
        partition = PARTITIONS[index] if index < len(PARTITIONS) else max(
            PARTITIONS, key=lambda p: fractions[p] * len(records) - len(result[p]))
        for identity in ids:
            result[partition].append(by_id[identity])
            assignments[identity] = partition
    for rows in result.values():
        rows.sort(key=lambda r: r["id"])
    check_leakage([Exercise.parse(r, p) for p, rows in result.items() for r in rows])
    return {"partitions": result, "assignments": assignments, "seed": seed,
            "source_sha256": digest(sorted(records, key=lambda r: r["id"])),
            "split_sha256": digest(assignments)}
