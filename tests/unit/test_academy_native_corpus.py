"""Validate the KICD-reference-only original Academy corpus against Sol's native loader."""
from pathlib import Path
import hashlib
import re

from mentra.data.documents import load_documents, select

DOCS = Path(__file__).resolve().parents[2] / "data/curricula/english/academy_native_v05/documents.jsonl"

def test_academy_native_schema_source_hashes_and_counts():
    docs = load_documents(DOCS)
    assert len(docs) == 216
    assert len(select(docs,"train")) == 184
    assert len(select(docs,"development")) == 32
    assert {d["source_batch"] for d in docs} == {"pilot","batch01","batch02","batch03"}
    assert all(hashlib.sha256(d["text"].encode("utf-8")).hexdigest() == d["sha256"] for d in docs)

def test_academy_native_cross_split_word_sequences():
    docs = load_documents(DOCS)
    def shingles(s):
        a = re.findall(r"[\\w']+", s.casefold())
        return {tuple(a[i:i+12]) for i in range(max(0,len(a)-11))}
    seen = set()
    for d in select(docs,"train"):
        seen.update(shingles(d["text"]))
    assert not any(seen.intersection(shingles(d["text"])) for d in select(docs,"development"))
