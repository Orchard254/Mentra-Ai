"""Durable, append-only records for completed adaptive lesson sessions.

Records contain evidence and trace summaries only. They never contain raw
student answers, training targets, checkpoints or authority to accept a model.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from ..tokenization.bpe import canonical_json
from .runner import SessionResult

SCHEMA = "mentra-adaptive-session-v1"


def session_report(result: SessionResult) -> dict:
    """Convert a completed session into a deterministic, answer-free record."""
    if not isinstance(result, SessionResult):
        raise TypeError("session records require a typed SessionResult")
    if not all(hasattr(result, field) for field in (
        "student_id", "status", "context", "trace", "turns", "checkpoint_sha256", "weights_sha256",
    )):
        raise ValueError("session result is incomplete")
    return {
        "student_id": result.student_id,
        "status": result.status,
        "turns": result.turns,
        "checkpoint_sha256": result.checkpoint_sha256,
        "weights_sha256": result.weights_sha256,
        "objective_id": result.context.curriculum.active_concept_id,
        "learner": [asdict(item) for item in result.context.learner.concepts],
        "trace": [asdict(item) for item in result.trace],
    }


def read_session_records(path: str | Path) -> list[dict]:
    """Read a session log, rejecting truncated or reordered evidence."""
    path = Path(path)
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    previous = None
    for record in records:
        if record.get("schema") != SCHEMA or not isinstance(record.get("record_sha256"), str):
            raise ValueError("invalid adaptive session record")
        payload = {key: value for key, value in record.items() if key != "record_sha256"}
        if (record.get("previous_record_sha256") != previous
            or hashlib.sha256(canonical_json(payload)).hexdigest() != record["record_sha256"]):
            raise ValueError("adaptive session log chain is broken")
        previous = record["record_sha256"]
    return records


def append_session_record(path: str | Path, result: SessionResult) -> dict:
    """Append one hash-chained session record atomically; return the written record."""
    path = Path(path)
    previous = read_session_records(path)
    record = {
        **session_report(result),
        "schema": SCHEMA,
        "previous_record_sha256": previous[-1]["record_sha256"] if previous else None,
    }
    record["record_sha256"] = hashlib.sha256(canonical_json(record)).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        handle.write(canonical_json(record) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    return record
