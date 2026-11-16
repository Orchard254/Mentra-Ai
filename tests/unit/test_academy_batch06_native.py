"""Native Academy Batch 06 and separately sourced TRAIN-only questions."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from mentra.data.documents import load_documents, select, validate_documents

ROOT=Path(__file__).resolve().parents[2]
BATCH=ROOT/"datasets/curricula/english/academy_batch06_grounded_reading_v0.8.0"
BASE=ROOT/"datasets/curricula/english/academy_native_v05/documents.jsonl"

def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def test_batch06_native_v2_validation_and_grade_balance():
    prior=load_documents(BASE)
    batch=load_documents(BATCH/"documents.jsonl")
    assert len(prior)==216 and len(batch)==12
    assert len(validate_documents(prior+batch))==228
    assert len(select(batch,"train"))==9 and len(select(batch,"development"))==3
    assert Counter((d["educational_level"],d["split"]) for d in batch)=={
        ("G1","train"):3,("G1","development"):1,
        ("G2","train"):3,("G2","development"):1,
        ("G3","train"):3,("G3","development"):1}
    assert all(hashlib.sha256(d["text"].encode("utf-8")).hexdigest()==d["sha256"]
        and d["approved"] is True and d["consent"]
        and d["license"]=="owner-authorized" and d["stage"]=="stories"
        for d in batch)

def test_batch06_questions_are_only_train_and_evidence_grounded():
    docs={d["id"]:d for d in load_documents(BATCH/"documents.jsonl")}
    rows=jsonl(BATCH/"train_guided_questions.jsonl")
    assert len(rows)==27 and len({r["id"] for r in rows})==27
    assert Counter(r["question_type"] for r in rows)=={"detail":9,"sequence":9,"reason":9}
    assert Counter(r["train_document_id"] for r in rows)=={
        d["id"]:3 for d in docs.values() if d["split"]=="train"}
    for r in rows:
        doc=docs[r["train_document_id"]]
        assert doc["split"]=="train" and r["train_document_sha256"]==doc["sha256"]
        assert r["evidence_quote"].casefold() in doc["text"].casefold()
        assert r["answer"].casefold() in r["evidence_quote"].casefold()
        assert r["included_in_canonical_lm_corpus"] is False
        assert r["approved_for_supervised_training"] is False
        assert r["not_an_examination"] is True

def test_batch06_internal_and_existing_split_phrase_isolation():
    docs=validate_documents(load_documents(BASE)+load_documents(BATCH/"documents.jsonl"))
    def shingles(text):
        words=re.findall(r"[a-z0-9']+",text.lower())
        return {tuple(words[i:i+12]) for i in range(max(0,len(words)-11))}
    training=set()
    for d in select(docs,"train"):
        training.update(shingles(d["text"]))
    assert all(not training.intersection(shingles(d["text"]))
               for d in select(docs,"development"))
