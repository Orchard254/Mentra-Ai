"""Second-pass observation comparison with explicit, provisional reasons.

This is a read-only, programmed comparison baseline, not neural pattern discovery,
semantic understanding, truth verification, or an accepted Academy learner.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from .continual import distinctive, tokenize
from .evidence import Proposition, parse_assertion

MAX_OBSERVATIONS = 250
MAX_EXAMPLES = 40
ORDER = (
    "contradiction", "same_source_claim", "reversed_roles",
    "shared_relation_object", "shared_relation_subject",
    "different_relations", "lexical_overlap_uninterpreted",
)
REASONS = {
    "contradiction": "Same subject, relation and object, but opposite source-asserted polarity; do not choose a truth.",
    "same_source_claim": "The supported syntax yields the same subject, relation, object and polarity; repeated assertion is not external verification.",
    "reversed_roles": "Same supported relation and entities, but subject/object positions are reversed; not automatically equivalent.",
    "shared_relation_object": "Different subjects participate in the same supported relation with the same object; this does not make the subjects identical.",
    "shared_relation_subject": "One subject participates in the same supported relation with different objects; no new fact follows.",
    "different_relations": "The same subject/object pair appears with different supported relations; do not merge them.",
    "lexical_overlap_uninterpreted": "Words overlap, but no supported relational reason was established. This is not semantic evidence.",
}


def _semantic_reason(a: Proposition, b: Proposition) -> str | None:
    same_pair = (a.subject, a.relation, a.object) == (b.subject, b.relation, b.object)
    if same_pair:
        return "same_source_claim" if a.polarity == b.polarity else "contradiction"
    if (a.relation == b.relation and a.subject == b.object and a.object == b.subject
            and a.polarity == b.polarity):
        return "reversed_roles"
    if a.polarity == b.polarity == "positive" and a.relation == b.relation:
        if a.object == b.object and a.subject != b.subject:
            return "shared_relation_object"
        if a.subject == b.subject and a.object != b.object:
            return "shared_relation_subject"
    if a.subject == b.subject and a.object == b.object and a.relation != b.relation:
        return "different_relations"
    return None


def _evidence(row: sqlite3.Row, parent: sqlite3.Row) -> dict:
    return {
        "observation_id": row["id"],
        "source": row["source"],
        "purpose": parent["purpose"],
        "span": [row["start"], row["end"]],
        "source_sha256": parent["sha256"],
        "quote": row["raw"],
    }


class PatternComparator:
    """Read-only second pass over source observations; never writes proposals."""

    def __init__(self, database: str | Path):
        self.database = Path(database)

    def compare(self, source: str | None = None, *, max_examples: int = MAX_EXAMPLES,
                max_observations: int = MAX_OBSERVATIONS) -> dict:
        if not 1 <= max_examples <= 200 or not 2 <= max_observations <= MAX_OBSERVATIONS:
            raise ValueError("max_examples must be 1..200; max_observations 2..250")
        if not self.database.is_file():
            raise FileNotFoundError(self.database)
        uri = f"file:{quote(self.database.resolve().as_posix())}?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            db.row_factory = sqlite3.Row
            clause = "WHERE o.source=?" if source is not None else ""
            sql = f"""SELECT o.id,o.source,o.ordinal,o.start,o.end,o.raw,n.recalled_tokens
                       FROM observations o LEFT JOIN notes n ON n.observation_id=o.id {clause}
                       ORDER BY o.source,o.ordinal LIMIT ?"""
            params = (source, max_observations + 1) if source is not None else (max_observations + 1,)
            rows = db.execute(sql, params).fetchall()
            if len(rows) > max_observations:
                raise ValueError("too many observations; compare a single source or reduce corpus")
            parents = {}
            for row in rows:
                if row["source"] not in parents:
                    parent = db.execute("SELECT original,sha256,purpose FROM documents WHERE source=?",
                                        (row["source"],)).fetchone()
                    if (parent is None or
                            hashlib.sha256(parent["original"].encode("utf-8")).hexdigest() != parent["sha256"]):
                        raise ValueError("source_integrity_failure: document hash mismatch")
                    parents[row["source"]] = parent
                doc = parents[row["source"]]["original"]
                if doc[row["start"]:row["end"]] != row["raw"]:
                    raise ValueError("source_integrity_failure: observation span mismatch")
        # Pass 1: only the earlier, compact memory sketch decides what merits attention.
        # Pass 2: revisit the original source solely for candidates selected by pass 1.
        records = []
        for row in rows:
            try:
                note = json.loads(row["recalled_tokens"])
                if not isinstance(note, list) or not all(isinstance(w, str) for w in note):
                    raise TypeError("invalid note structure")
            except (TypeError, ValueError) as exc:
                raise ValueError("memory_integrity_failure: missing or invalid temporary note") from exc
            records.append((_evidence(row, parents[row["source"]]),
                            set(distinctive(note))))
        counts: Counter[str] = Counter()
        examples = []
        attention_pairs = 0
        for i, (left, lt) in enumerate(records):
            for right, rt in records[i + 1:]:
                shared_sketch = sorted(lt & rt)
                if not shared_sketch:
                    continue  # This pair was not attended to; no source interpretation.
                attention_pairs += 1
                lp, rp = parse_assertion(left["quote"]), parse_assertion(right["quote"])
                reason = _semantic_reason(lp, rp) if lp is not None and rp is not None else None
                shared = sorted(set(distinctive(tokenize(left["quote"]))) &
                                set(distinctive(tokenize(right["quote"]))))
                if reason is None and len(shared) < 2:
                    continue
                kind = reason or "lexical_overlap_uninterpreted"
                counts[kind] += 1
                examples.append({
                    "kind": kind, "reason": REASONS[kind],
                    "state": "provisional_not_truth", "shared_memory_tokens": shared_sketch,
                    "shared_words": shared,
                    "left": left, "right": right,
                    "interpreter_support": "both_supported" if lp is not None and rp is not None else "incomplete_or_unrecognized",
                })
        priority = {label: i for i, label in enumerate(ORDER)}
        examples.sort(key=lambda x: (priority[x["kind"]], x["left"]["source"],
                                     x["left"]["observation_id"], x["right"]["source"],
                                     x["right"]["observation_id"]))
        return {
            "status": "provisional_comparison_only", "source_filter": source,
            "method": "temporary_note_attention_then_programmed_source_investigation_not_neural_learning",
            "observations_compared": len(records), "attention_pairs": attention_pairs,
            "candidate_pairs": len(examples),
            "counts_by_reason": {kind: counts[kind] for kind in ORDER if counts[kind]},
            "examples_truncated": len(examples) > max_examples,
            "examples": examples[:max_examples],
            "warning": "Similar observations are not necessarily the same fact or meaning. No knowledge was merged.",
        }
