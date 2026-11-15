"""Batch 07 source integrity and separation tests (not a model mastery exam)."""
import hashlib
import json
import re
from pathlib import Path
from mentra.data.documents import load_documents

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/curricula/english/academy_batch07_sentence_composition_v0.9.0"


def test_native_batch07():
    docs = load_documents(BASE / "documents.jsonl")
    assert len(docs) == 20
    assert sum(x["split"] == "train" for x in docs) == 16
    assert sum(x["split"] == "development" for x in docs) == 4
    assert {x["focus_skill"] for x in docs} == {"roles", "assembly", "agreement", "reversal"}
    assert all(hashlib.sha256(x["text"].encode()).hexdigest() == x["sha256"] for x in docs)


def test_guided_targets_not_in_dev_or_canonical_corpus():
    docs = {x["id"]: x for x in load_documents(BASE / "documents.jsonl")}
    tasks = [json.loads(line) for line in (BASE / "train_guided_tasks.jsonl").read_text().splitlines() if line]
    assert len(tasks) == 32
    assert len({x["prompt"] for x in tasks}) == 32
    for q in tasks:
        d = docs[q["train_document_id"]]
        assert d["split"] == "train"
        assert q["train_document_sha256"] == d["sha256"]
        assert q["answer"].strip()
        assert not q["approved_for_supervised_training"]
        assert not q["included_in_canonical_lm_corpus"]
        assert q["not_an_examination"]


def test_internal_split_has_no_shared_twelve_word_window():
    docs = load_documents(BASE / "documents.jsonl")
    def windows(text):
        w = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.lower())
        return {tuple(w[i:i+12]) for i in range(len(w) - 11)}
    tr = set().union(*(windows(x["text"]) for x in docs if x["split"] == "train"))
    dev = set().union(*(windows(x["text"]) for x in docs if x["split"] == "development"))
    assert tr.isdisjoint(dev)
