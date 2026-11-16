"""Contract and provenance tests for original Mentra Academy Batch 05."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from mentra.data.documents import load_documents, select

DIRECTORY = (
    Path(__file__).resolve().parents[2]
    / "datasets/curricula/english/academy_batch05_v0.7.0"
)


def test_batch05_loads_native_v2_without_changing_student():
    docs = load_documents(DIRECTORY / "documents.jsonl")
    assert len(docs) == 16
    assert len(select(docs, "train")) == 12
    assert len(select(docs, "development")) == 4
    assert {d["educational_level"] for d in docs} == {"G1", "G2", "G3"}
    assert all(
        hashlib.sha256(d["text"].encode("utf-8")).hexdigest() == d["sha256"]
        and d["license"] == "owner-authorized"
        and d["approved"] is True
        and d["consent"]
        and d["source_batch"] == "batch05"
        for d in docs
    )


def test_batch05_training_development_long_phrase_isolation():
    docs = load_documents(DIRECTORY / "documents.jsonl")

    def shingles(text: str) -> set[tuple[str, ...]]:
        words = re.findall(r"[\w']+", text.casefold())
        return {tuple(words[i:i + 12]) for i in range(len(words) - 11)}

    train = set()
    for d in select(docs, "train"):
        train.update(shingles(d["text"]))
    for d in select(docs, "development"):
        assert not (shingles(d["text"]) & train)


def test_batch05_guided_questions_are_train_only_not_extra_lm_texts():
    docs = load_documents(DIRECTORY / "documents.jsonl")
    train_ids = {d["id"] for d in select(docs, "train")}
    questions = [
        json.loads(line)
        for line in (DIRECTORY / "public_guided_questions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(questions) == 24
    assert {q["train_document_id"] for q in questions} == train_ids
    assert all(
        q["question"].strip()
        and q["answer"].strip()
        and q["included_in_canonical_lm_corpus"] is False
        and q["public_status"] == "guided_training_practice_not_sealed"
        for q in questions
    )
