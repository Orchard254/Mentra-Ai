"""Verify the Academy school-grade coverage index without modifying native sources."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/curricula/academy_materials_v1"
BATCHES = ("academy_native_v05","academy_batch04_v0.6.0","academy_batch05_v0.7.0","academy_batch06_grounded_reading_v0.8.0","academy_batch07_sentence_composition_v0.9.0","academy_batch08_grammar_relations_v1.0.0")
def read(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
def test_grade_source_index_preserves_originals():
    idx=read(BASE/"source_grade_index.jsonl")
    original={}
    for batch in BATCHES:
        for doc in read(ROOT/"data/curricula/english"/batch/"documents.jsonl"):
            assert doc["id"] not in original
            original[doc["id"]]=doc
    assert len(idx)==len(original)==328
    assert len({x["document_id"] for x in idx})==328
    counts={}
    for entry in idx:
        d=original[entry["document_id"]]
        assert entry["split"]==d["split"] and entry["text_sha256"]==d["sha256"]
        assert entry["native_stage"]==d["stage"]
        expected=d.get("educational_level") or d.get("original_grade")
        if not expected and d.get("source_batch")=="batch02":
            expected=d.get("original_stage")
        if expected not in ("PP1","PP2","G1","G2","G3"):
            expected=None
        assert entry["grade"]==expected
        assert entry["alignment_verified"] is False and entry["lesson_started"] is False
        counts[expected]=counts.get(expected,0)+1
    assert counts=={"PP1":35,"PP2":34,"G1":46,"G2":47,"G3":50,None:116}
def test_school_grades_are_not_mistaken_for_internal_stages():
    units=read(BASE/"units.jsonl")
    assert len(units)==53
    assert all(x["training_enabled"] is False for x in units)
    assert all(x["school_grade_label_status"]=="provisional_educational_mapping_not_kicd_certified" for x in units)
    assert all(set(x["school_grade_targets"]).issubset({"PP1","PP2","G1","G2","G3"}) for x in units)
    meta=json.loads((BASE/"grade_catalog.json").read_text(encoding="utf-8"))
    assert meta["totals"]=={"total":328,"train":269,"development":59,"school_grade_assigned":212,"unassigned":116}
    assert meta["training_started"] is False and meta["school_grade_complete"] is False
