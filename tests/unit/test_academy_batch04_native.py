"""Batch 04 is native V2 data, safe to combine once with v0.5.0."""
from pathlib import Path
import hashlib
import re

from mentra.data.documents import load_documents, select, validate_documents

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/curricula/english/academy_native_v05/documents.jsonl"
BATCH = ROOT / "data/curricula/english/academy_batch04_v0.6.0/documents.jsonl"


def test_batch04_and_original_academy_combined_loader_contract():
    base = load_documents(BASE)
    batch = load_documents(BATCH)
    assert len(base) == 216
    assert len(batch) == 40
    records = validate_documents(base + batch)
    assert len(records) == 256
    assert len(select(records, "train")) == 216
    assert len(select(records, "development")) == 40
    assert all(
        r["approved"] is True
        and r["license"] == "owner-authorized"
        and r["consent"]
        and r["sha256"] == hashlib.sha256(r["text"].encode("utf-8")).hexdigest()
        for r in records
    )


def test_combined_train_dev_twelve_word_ngrams_disjoint():
    records = validate_documents(load_documents(BASE) + load_documents(BATCH))

    def shingles(text):
        words = re.findall(r"[\w']+", text.casefold())
        return {tuple(words[i:i+12]) for i in range(len(words)-11)}

    train_ngrams = set()
    for r in select(records, "train"):
        train_ngrams.update(shingles(r["text"]))
    for r in select(records, "development"):
        assert not (shingles(r["text"]) & train_ngrams)
