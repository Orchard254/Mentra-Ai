"""Batch 08 source integrity, question alignment, and split isolation."""
import hashlib
import json
import re
from pathlib import Path

from mentra.data.documents import load_documents

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/curricula/english/academy_batch08_grammar_relations_v1.0.0"
SKILLS = {"pronoun_reference", "time_and_verbs", "negation", "question_formation"}

def rows(file):
    return [json.loads(line) for line in (BASE / file).read_text(encoding="utf-8").splitlines() if line]

def shingles(text):
    words = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.lower())
    return {tuple(words[i:i+12]) for i in range(len(words)-11)}

def test_native_batch08_and_scope():
    docs = load_documents(BASE / "documents.jsonl")
    assert len(docs) == 24
    assert sum(d["split"] == "train" for d in docs) == 16
    assert sum(d["split"] == "development" for d in docs) == 8
    assert {d["focus_skill"] for d in docs} == SKILLS
    assert all(d["stage"] == "sentences" for d in docs)
    assert all(hashlib.sha256(d["text"].encode()).hexdigest() == d["sha256"] for d in docs)

def test_guided_and_public_dev_are_separate():
    docs = {d["id"]: d for d in load_documents(BASE / "documents.jsonl")}
    q = rows("train_guided_tasks.jsonl")
    p = rows("development_prompts_no_answers.jsonl")
    assert len(q) == 32 and len(p) == 16
    assert len({item["prompt"] for item in q}) == len(q)
    for item in q:
        assert docs[item["source_document_id"]]["split"] == "train"
        assert item["source_document_sha256"] == docs[item["source_document_id"]]["sha256"]
        assert not item["approved_for_supervised_training"]
        assert not item["included_in_canonical_lm_corpus"]
        assert item["answer"].strip()
    for item in p:
        assert docs[item["source_document_id"]]["split"] == "development"
        assert "answer" not in item and "expected" not in item
        assert item["not_a_sealed_exam"]

def test_lexical_separation_from_existing_source_banks():
    docs = load_documents(BASE / "documents.jsonl")
    train = set().union(*(shingles(d["text"]) for d in docs if d["split"] == "train"))
    dev = set().union(*(shingles(d["text"]) for d in docs if d["split"] == "development"))
    assert train.isdisjoint(dev)
    old = []
    for name in ("academy_native_v05", "academy_batch04_v0.6.0", "academy_batch05_v0.7.0", "academy_batch06_grounded_reading_v0.8.0", "academy_batch07_sentence_composition_v0.9.0"):
        old.extend(load_documents(BASE.parent / name / "documents.jsonl"))
    assert len(old) == 304
    old_shingles = set().union(*(shingles(d["text"]) for d in old))
    assert (train | dev).isdisjoint(old_shingles)
    old_text = {" ".join(d["text"].lower().split()) for d in old}
    assert all(" ".join(d["text"].lower().split()) not in old_text for d in docs)
