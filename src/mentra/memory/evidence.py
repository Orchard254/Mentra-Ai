"""Conservative, evidence-only reader for a tiny documented grammar.

This is a rule-based prototype, NOT native Mentra reasoning or neural learning.
A matching sentence is a source assertion, never independently established truth.
Unsupported grammar must abstain instead of inferring from shared keywords.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .continual import ReadingMemory, connect

WORD = r"[\w]+(?:'[\w]+)?"
TERM = rf"(?:{WORD})(?:\s+{WORD}){{0,3}}"
ARTICLE = r"(?:the|an|a)\s+"
ACT = {"eats": "eat", "eat": "eat", "ate": "eat", "drinks": "drink",
       "drink": "drink", "follows": "follow", "follow": "follow",
       "protects": "protect", "protect": "protect"}
VERB = "|".join(sorted(ACT, key=len, reverse=True))
BASE = "|".join(sorted(set(ACT.values()), key=len, reverse=True))
PASSIVE = {"eaten": "eat", "drunk": "drink", "followed": "follow", "protected": "protect"}
RISKY = re.compile(
    r"[\"“”‘’]|\b(?:advertisement|quote|quoted|claim|claimed|"
    r"alleged|story|fiction|book|printed|example|says|said|witness|report|according|"
    r"rumor|rumour|hypothetical|suppose|if|perhaps|maybe)\b", re.I,
)
IRREGULAR = {"was", "were", "is", "not", "never", "did", "does", "has", "have", "but", "and", "or"}


@dataclass(frozen=True)
class Proposition:
    subject: str
    relation: str
    object: str
    polarity: str  # 'positive' or 'negative'; a SOURCE claim, not truth


def _term(s: str) -> str | None:
    s = re.sub(r"^(?:the|a|an)\s+", "", s.strip().casefold())
    words = s.split()
    if not 1 <= len(words) <= 4 or any(w in IRREGULAR for w in words):
        return None
    return s


def _build(subject: str, relation: str, obj: str, negative: bool) -> Proposition | None:
    a, b = _term(subject), _term(obj)
    if a is None or b is None or a == b:
        return None
    return Proposition(a, relation, b, "negative" if negative else "positive")


def parse_assertion(sentence: str) -> Proposition | None:
    """Only complete direct clauses with trusted *syntax*, never hearsay/quotes.

    Syntax matching is *not* truth verification. Unrecognized forms abstain.
    """
    raw = sentence.strip()
    # Questions and exclamations are observations, not direct assertions.
    # Removing ? or ! before matching formerly made questions appear factual.
    if any(mark in raw for mark in ("?", "!", "؟", "！")):
        return None
    s = raw.rstrip(". ").casefold()
    if RISKY.search(s) or "\n" in s or "," in s or ";" in s or ":" in s:
        return None
    negated_wrapper = False
    prefix = "it is not true that "
    if s.startswith(prefix):
        negated_wrapper = True
        s = s[len(prefix):]
    # A negated wrapper around a negative assertion is ambiguous in this pilot.
    if negated_wrapper and re.search(r"\b(?:not|never|no)\b", s):
        return None
    patterns = [
        (rf"(?:{ARTICLE})?({TERM}?)\s+is\s+(not\s+)?(?:a\s+type\s+of|an|a)\s+({TERM})", "type_of"),
        (rf"(?:{ARTICLE})?({TERM}?)\s+does\s+not\s+({BASE})\s+({TERM})", "negverb"),
        (rf"(?:{ARTICLE})?({TERM}?)\s+(never\s+)?({VERB})\s+({TERM})", "verb"),
        (rf"(?:{ARTICLE})?({TERM}?)\s+is\s+(not\s+)?near\s+(?:{ARTICLE})?({TERM})", "near"),
        (rf"(?:{ARTICLE})?({TERM}?)\s+is\s+(eaten|drunk|followed|protected)\s+by\s+(?:{ARTICLE})?({TERM})", "passive"),
    ]
    for pattern, kind in patterns:
        match = re.fullmatch(pattern, s)
        if not match:
            continue
        parts = match.groups()
        if kind == "type_of":
            return _build(parts[0], "type_of", parts[2], bool(parts[1]) ^ negated_wrapper)
        if kind == "negverb":
            return _build(parts[0], parts[1], parts[2], not negated_wrapper)
        if kind == "verb":
            return _build(parts[0], ACT[parts[2]], parts[3], bool(parts[1]) ^ negated_wrapper)
        if kind == "near":
            return _build(parts[0], "near", parts[2], bool(parts[1]) ^ negated_wrapper)
        if kind == "passive":
            return _build(parts[2], PASSIVE[parts[1]], parts[0], negated_wrapper)
    return None


def parse_question(question: str) -> Proposition | tuple[str, str] | None:
    q = question.strip().rstrip("? ").casefold()
    if not q or RISKY.search(q):
        return None
    m = re.fullmatch(rf"what\s+does\s+(?:{ARTICLE})?({TERM}?)\s+(eat|drink|follow|protect)", q)
    if m:
        entity = _term(m[1])
        return (entity, m[2]) if entity else None
    m = re.fullmatch(rf"(?:is|are)\s+(?:{ARTICLE})?({TERM}?)\s+(?:a\s+type\s+of|an|a)\s+({TERM})", q)
    if m:
        return _build(m[1], "type_of", m[2], False)
    m = re.fullmatch(rf"(?:is|are)\s+(?:{ARTICLE})?({TERM}?)\s+near\s+(?:{ARTICLE})?({TERM})", q)
    if m:
        return _build(m[1], "near", m[2], False)
    m = re.fullmatch(rf"does\s+(?:{ARTICLE})?({TERM}?)\s+(eat|drink|follow|protect)\s+(?:{ARTICLE})?({TERM})", q)
    if m:
        return _build(m[1], m[2], m[3], False)
    return None


class EvidenceReader:
    """Query source assertions without installing them as new knowledge."""

    def __init__(self, database: str | Path):
        self.database = Path(database)
        self.memory = ReadingMemory(database)

    def ask(self, question: str, source: str | None = None) -> dict:
        query = parse_question(question)
        result = {"question": question, "source_filter": source,
                  "method": "rule_based_open_book_source_retrieval_not_neural",
                  "answer": None, "status": "insufficient_evidence", "evidence": [],
                  "warning": "A source assertion is not an externally verified fact."}
        if query is None:
            result["status"] = "unsupported_question"
            return result
        with connect(self.database) as db:
            if source is None:
                rows = db.execute("""SELECT o.id,o.source,o.ordinal,o.start,o.end,o.raw,d.sha256
                                      FROM observations o JOIN documents d ON o.source=d.source
                                      ORDER BY o.source,o.ordinal""").fetchall()
            else:
                rows = db.execute("""SELECT o.id,o.source,o.ordinal,o.start,o.end,o.raw,d.sha256
                                      FROM observations o JOIN documents d ON o.source=d.source
                                      WHERE o.source=? ORDER BY o.ordinal""", (source,)).fetchall()
            # Open-book questions must verify provenance before using any row.
            # Otherwise a changed negative statement can erase contradictions.
            documents = {}
            for row in rows:
                if row["source"] not in documents:
                    doc = db.execute("SELECT original,sha256 FROM documents WHERE source=?",
                                     (row["source"],)).fetchone()
                    valid = (doc is not None and
                             hashlib.sha256(doc["original"].encode("utf-8")).hexdigest() == doc["sha256"])
                    documents[row["source"]] = doc["original"] if valid else None
                original = documents[row["source"]]
                if original is None or original[row["start"]:row["end"]] != row["raw"]:
                    result["status"] = "source_integrity_failure"
                    result["warning"] = "Stored document or observation no longer matches its recorded source hash/span."
                    return result
        positive, negative = [], []
        for row in rows:
            p = parse_assertion(row["raw"])
            if p is None or p.subject != (query[0] if isinstance(query, tuple) else query.subject):
                continue
            rel = query[1] if isinstance(query, tuple) else query.relation
            if p.relation != rel or (not isinstance(query, tuple) and p.object != query.object):
                continue
            evidence = {"observation_id": row["id"], "source": row["source"],
                        "ordinal": row["ordinal"], "span": [row["start"], row["end"]],
                        "source_sha256": row["sha256"], "quote": row["raw"],
                        "parsed_claim": {"subject": p.subject, "relation": p.relation,
                                         "object": p.object, "polarity": p.polarity}}
            (positive if p.polarity == "positive" else negative).append(evidence)
        result["evidence"] = (positive + negative)[:20]
        result["positive_count"] = len(positive)
        result["negative_count"] = len(negative)
        if isinstance(query, tuple):
            pos_objects = {x["parsed_claim"]["object"] for x in positive}
            neg_objects = {x["parsed_claim"]["object"] for x in negative}
            # A statement denying a different object does not contradict what was eaten.
            if pos_objects & neg_objects:
                result["status"] = "conflicting_source_statements"
                return result
            if not positive:
                return result  # Negative statements cannot answer an open-ended question.
        if positive and negative and not isinstance(query, tuple):
            result["status"] = "conflicting_source_statements"
        elif positive:
            result["status"] = "source_asserts"
            if isinstance(query, tuple):
                objects = sorted({x["parsed_claim"]["object"] for x in positive})
                result["answer"] = f"The recorded text states that {query[0]} {query[1]}s {', '.join(objects)}."
            else:
                result["answer"] = "The recorded text supports this statement; it has not been independently verified."
        elif negative:
            result["status"] = "source_denies"
            result["answer"] = "The recorded text explicitly denies this statement; it has not been independently verified."
        return result

    def study(self, text: str, source: str, purpose: str = "observe", *,
              question: str | None = None, review: bool = False) -> dict:
        """One auditable read → closed recall → pattern proposals → optional review → query."""
        reading = self.memory.read(text, source, purpose)
        closed_book = self.memory.recall(source)
        proposals_before = self.memory.discover(source)
        revision = self.memory.review(source) if review else None
        proposals_after = self.memory.discover(source) if review else None
        return {"reading": reading, "closed_book": closed_book,
                "proposals": proposals_before, "review": revision,
                "proposals_after_review": proposals_after,
                "question": self.ask(question, source) if question else None,
                "model_weights_updated": False,
                "note": "Programmed observation and source retrieval, not learned comprehension."}