"""Native V2 validation for Mentra Academy's consolidated original corpus."""

import hashlib
import re
from pathlib import Path

from mentra.data.documents import load_documents, select

DOCS = (
    Path(__file__).resolve().parents[2]
    / "datasets/curricula/english/academy_native_v05/documents.jsonl"
)


def test_academy_native_schema_source_hashes_and_counts():
    docs = load_documents(DOCS)
    assert len(docs) == 216
    assert len(select(docs, "train")) == 184
    assert len(select(docs, "development")) == 32
    assert {d["source_batch"] for d in docs} == {
        "pilot", "batch01", "batch02", "batch03"
    }
    assert all(
        hashlib.sha256(d["text"].encode("utf-8")).hexdigest() == d["sha256"]
        for d in docs
    )


def test_academy_native_cross_split_word_sequences():
    docs = load_documents(DOCS)

    def shingles(s):
        words = re.findall(r"[\w']+", s.casefold())
        return {
            tuple(words[i:i + 12])
            for i in range(max(0, len(words) - 11))
        }

    train_phrases = set()
    for doc in select(docs, "train"):
        train_phrases.update(shingles(doc["text"]))
    for doc in select(docs, "development"):
        assert not train_phrases.intersection(shingles(doc["text"]))


def test_academy_original_rights_and_source_tracking():
    docs = load_documents(DOCS)
    assert all(
        d["license"] == "owner-authorized"
        and d["approved"] is True
        and d["consent"]
        and d["source_branch_commit"]
        and d["source_file"]
        for d in docs
    )


def test_reading_about_correspondence_is_not_letter_identity():
    docs = {d['id']: d for d in load_documents(DOCS)}
    for identity in ('academy-batch02-B02-READ-012', 'academy-batch02-B02-READ-018'):
        assert docs[identity]['stage'] == 'stories'
        assert docs[identity]['source_kind'] == 'reading'
        assert docs[identity]['stage_mapping_reason'] == 'connected_reading_manual_review_not_letter_identity'
