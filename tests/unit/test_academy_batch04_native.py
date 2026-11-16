"""Validate original Batch04 skills and current prospective Academy union."""
import hashlib
import json
import re
from pathlib import Path
from mentra.data.documents import load_documents, select, validate_documents

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"datasets/curricula/english/academy_native_v05/documents.jsonl"
B4=ROOT/"datasets/curricula/english/academy_batch04_v0.6.0"
B5=ROOT/"datasets/curricula/english/academy_batch05_v0.7.0/documents.jsonl"
B6=ROOT/"datasets/curricula/english/academy_batch06_grounded_reading_v0.8.0/documents.jsonl"

def test_native_union_after_batch04_corrections():
    original=load_documents(BASE)
    batch4=load_documents(B4/"documents.jsonl")
    newer=load_documents(B5)+load_documents(B6)
    assert (len(original),len(batch4),len(newer))==(216,40,28)
    combined=validate_documents(original+batch4+newer)
    assert len(combined)==284
    assert len(select(combined,"train"))==237
    assert len(select(combined,"development"))==47
    assert all(x["sha256"]==hashlib.sha256(x["text"].encode("utf-8")).hexdigest() for x in combined)

def test_original_skill_ids_preserved_and_terminology_corrected():
    graph=[json.loads(x) for x in (B4/"lesson_graph.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    receipt=json.loads((B4/"editorial_change_receipt.json").read_text(encoding="utf-8"))
    docs={x["id"]:x for x in load_documents(B4/"documents.jsonl")}
    assert len(graph)==20 and len({x["skill_id"] for x in graph})==20
    assert all(x["teaching_document_id"] in docs for x in graph)
    assert len(receipt["changes"])==9
    for row in receipt["changes"]:
        doc=docs[row["id"]]
        assert doc["split"]=="train"
        assert doc["sha256"]==row["new_sha256"]!=row["old_sha256"]
        assert not re.search(r"\b(?:nouns?|verbs?|pronouns?|subjects?)\b",doc["text"],re.IGNORECASE)

def test_12word_train_dev_phrase_isolation():
    union=validate_documents(load_documents(BASE)+load_documents(B4/"documents.jsonl")+load_documents(B5)+load_documents(B6))
    def shingles(s):
        w=re.findall(r"[\w']+",s.casefold())
        return {tuple(w[i:i+12]) for i in range(len(w)-11)}
    seen=set()
    for x in select(union,"train"):seen.update(shingles(x["text"]))
    for x in select(union,"development"):
        assert not seen.intersection(shingles(x["text"]))
