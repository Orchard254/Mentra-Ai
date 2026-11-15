"""Provenance-aware active reading memory, NOT a neural learner or truth engine.

The original passages are saved for review/audit. Closed-book recall reads ONLY
compact notes; proposals are surface-level candidates, never promoted facts.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

WORDS = re.compile(r"[\w]+(?:'[\w]+)?", re.UNICODE)
SENTENCES = re.compile(r"[^.!?\n]+[.!?]?", re.UNICODE)
STOP = frozenset("the a an is are was were has have had of to in for from by at on with that as and or it this these those he she they be been then if".split())
SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS documents (
 source TEXT PRIMARY KEY, sha256 TEXT NOT NULL, purpose TEXT NOT NULL,
 original TEXT NOT NULL, headings TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS observations (
 id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL,
 ordinal INTEGER NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
 raw TEXT NOT NULL, tokens TEXT NOT NULL, signals TEXT NOT NULL,
 FOREIGN KEY(source) REFERENCES documents(source), UNIQUE(source, ordinal)
);
CREATE TABLE IF NOT EXISTS notes (
 observation_id INTEGER PRIMARY KEY, recalled_tokens TEXT NOT NULL,
 reviews INTEGER NOT NULL DEFAULT 0,
 FOREIGN KEY(observation_id) REFERENCES observations(id)
);
CREATE TABLE IF NOT EXISTS proposals (
 source TEXT NOT NULL, observation_a INTEGER NOT NULL, observation_b INTEGER NOT NULL,
 shared TEXT NOT NULL, score REAL NOT NULL, state TEXT NOT NULL DEFAULT 'provisional',
 PRIMARY KEY(source, observation_a, observation_b)
);
"""


def tokenize(text: str) -> list[str]:
    """Case-preserving original token order is retained in the observation."""
    return WORDS.findall(text)


def distinctive(tokens: list[str]) -> list[str]:
    return [w.lower() for w in tokens if w.lower() not in STOP and len(w) > 1]


def spans(text: str) -> list[tuple[int, int, str]]:
    """Minimal sentence splitting; headings and very short fragments are skipped."""
    found = []
    for match in SENTENCES.finditer(text):
        original = match.group()
        if original.lstrip().startswith("#"):
            continue
        value = original.strip()
        if len(tokenize(value)) < 3:
            continue
        start = match.start() + (len(original) - len(original.lstrip()))
        found.append((start, start + len(value), value))
    return found


def surface_signals(raw: str) -> dict:
    """Candidate surface flags only, NOT semantic or factual interpretation."""
    low = raw.casefold()
    return {
        "negation_cue": bool(re.search(r"\b(?:not|never|no|didn't|doesn't|isn't)\b", low)),
        "quotation_cue": ('"' in raw or "'" in raw or bool(re.search(r"\b(?:poster|quoted|alleged|claimed)\b", low))),
        "direction_retained": True,
        "semantic_relation": "unknown",
        "asserted_fact": "unverified",
    }


@contextmanager
def connect(path: str | Path) -> Iterator[sqlite3.Connection]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path))
    db.row_factory = sqlite3.Row
    try:
        db.executescript(SCHEMA)
        yield db
        db.commit()
    finally:
        db.close()


class ReadingMemory:
    """Observation ledger and closed-book notes, with explicit source boundary."""

    def __init__(self, database: str | Path):
        self.database = Path(database)

    def read(self, text: str, source: str, purpose: str = "observe") -> dict:
        if not source.strip():
            raise ValueError("source identity is required")
        if not text.strip() or len(text.encode("utf-8")) > 3_000_000:
            raise ValueError("nonempty document <=3 MB required")
        checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
        headings = [line.strip().lstrip("# ").strip() for line in text.splitlines()
                    if line.lstrip().startswith("#")]
        with connect(self.database) as db:
            old = db.execute("SELECT sha256 FROM documents WHERE source=?", (source,)).fetchone()
            if old:
                if old["sha256"] != checksum:
                    raise ValueError("source name already exists with different content; use a new source ID")
                count = db.execute("SELECT COUNT(*) FROM observations WHERE source=?", (source,)).fetchone()[0]
                return {"source": source, "observations": count, "sha256": checksum, "reimported": True}
            db.execute("INSERT INTO documents VALUES(?,?,?,?,?)",
                       (source, checksum, purpose, text, json.dumps(headings)))
            for order, (start, end, sentence) in enumerate(spans(text)):
                terms = tokenize(sentence)
                signals = surface_signals(sentence)
                cursor = db.execute(
                    "INSERT INTO observations(source,ordinal,start,end,raw,tokens,signals) VALUES(?,?,?,?,?,?,?)",
                    (source, order, start, end, sentence, json.dumps(terms), json.dumps(signals)))
                db.execute("INSERT INTO notes(observation_id,recalled_tokens,reviews) VALUES(?,?,0)",
                           (cursor.lastrowid, json.dumps(terms[:4])))
            return {"source": source, "observations": len(spans(text)), "sha256": checksum,
                    "purpose": purpose, "headings": headings, "reimported": False}

    def recall(self, source: str) -> list[dict]:
        """Closed-book: this query NEVER selects observations.raw/documents.original."""
        with connect(self.database) as db:
            rows = db.execute("""SELECT o.id, o.ordinal, n.recalled_tokens, n.reviews
                                 FROM observations o JOIN notes n ON o.id=n.observation_id
                                 WHERE o.source=? ORDER BY o.ordinal""", (source,)).fetchall()
        return [{"id": r["id"], "ordinal": r["ordinal"],
                 "memory": json.loads(r["recalled_tokens"]), "reviews": r["reviews"],
                 "status": "partial_recall_not_a_fact"} for r in rows]

    def inspect(self, observation_id: int) -> dict:
        """Explicitly authorized source access for audits, NOT closed-book recall."""
        with connect(self.database) as db:
            row = db.execute("SELECT * FROM observations WHERE id=?", (observation_id,)).fetchone()
            if row is None:
                raise KeyError(observation_id)
            parent = db.execute("SELECT original,sha256 FROM documents WHERE source=?",
                                (row["source"],)).fetchone()
            source_hash = hashlib.sha256(parent["original"].encode("utf-8")).hexdigest()
            if (source_hash != parent["sha256"] or
                    parent["original"][row["start"]:row["end"]] != row["raw"]):
                raise ValueError("observation source hash or span no longer matches stored provenance")
            return {"id": row["id"], "source": row["source"], "span": [row["start"], row["end"]],
                    "original": row["raw"], "signals": json.loads(row["signals"]),
                    "source_sha256": parent["sha256"]}

    def review(self, source: str, max_tokens: int = 5) -> dict:
        """Only this phase may use source text to correct compact notes."""
        if max_tokens < 5 or max_tokens > 64:
            raise ValueError("max_tokens must be 5..64")
        with connect(self.database) as db:
            rows = db.execute("""SELECT o.id,o.tokens,n.recalled_tokens,n.reviews
                                 FROM observations o JOIN notes n ON o.id=n.observation_id
                                 WHERE o.source=? ORDER BY o.ordinal""", (source,)).fetchall()
            if not rows:
                raise KeyError(source)
            all_terms = [json.loads(r["tokens"]) for r in rows]
            df = Counter(w for terms in all_terms for w in set(distinctive(terms)))
            n_sentences = len(rows)
            added = []
            for r, terms in zip(rows, all_terms):
                memory = json.loads(r["recalled_tokens"])
                if len(memory) >= max_tokens:
                    continue
                remaining = [(i, w) for i, w in enumerate(terms) if i >= len(terms[:4]) and w not in memory]
                if not remaining:
                    continue
                # One gap per review pass, prioritizing a distinctive, document-rare word.
                _, chosen = max(remaining, key=lambda x: (
                    (math.log((n_sentences + 1) / (df[x[1].lower()] + 1))
                     if x[1].lower() not in STOP else -1), -x[0]))
                memory.append(chosen)
                db.execute("UPDATE notes SET recalled_tokens=?,reviews=? WHERE observation_id=?",
                           (json.dumps(memory), r["reviews"] + 1, r["id"]))
                added.append({"observation_id": r["id"], "gap_word": chosen})
            return {"source": source, "observations_reviewed": len(rows),
                    "gaps_repaired": len(added), "detail": added,
                    "warning": "word-level source correction, not semantic learning"}

    def discover(self, source: str, minimum_shared: int = 2) -> list[dict]:
        """Compare TEMPORARY memories; proposals never imply truth or synonymy."""
        notes = self.recall(source)
        if len(notes) > 500:
            raise ValueError("provisional pair comparison limited to 500 observations")
        results = []
        with connect(self.database) as db:
            for i, a in enumerate(notes):
                for b in notes[i+1:]:
                    common = sorted(set(distinctive(a["memory"])) & set(distinctive(b["memory"])))
                    if len(common) < minimum_shared:
                        continue
                    union = set(distinctive(a["memory"])) | set(distinctive(b["memory"]))
                    score = len(common) / max(len(union), 1)
                    db.execute("""INSERT OR REPLACE INTO proposals(source, observation_a,observation_b,shared,score,state)
                                  VALUES(?,?,?,?,?,'provisional')""",
                               (source, a["id"], b["id"], json.dumps(common), score))
                    results.append({"a": a["id"], "b": b["id"], "shared": common,
                                    "score": round(score, 4), "state": "provisional_not_truth"})
        return sorted(results, key=lambda r: (-r["score"], r["a"], r["b"]))


def retained_token_coverage(text: str, notes: list[list[str]]) -> tuple[int, int]:
    """Toy memory metric: how many distinctive word occurrences are in notes."""
    observed = [tokenize(s) for _, _, s in spans(text)]
    recalled, total = 0, 0
    for words, kept in zip(observed, notes):
        candidates = distinctive(words)
        kept_bag = Counter(distinctive(kept))
        total += len(candidates)
        for word in candidates:
            if kept_bag[word] > 0:
                recalled += 1
                kept_bag[word] -= 1
    return recalled, total