"""Validate contrastive F1-F4 and K0-K1 examples without training."""
import json
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "data/curricula/academy_materials_v1"
GROUPS = ("foundation", "early_literacy", "advanced_language")

def load(name):
    return [json.loads(s) for s in (BASE/name).read_text(encoding="utf-8").splitlines() if s.strip()]

def test_f1_f4_k0_k1_coverage_and_frozen_training():
    units = {r["id"]:r for r in load("units.jsonl")}
    examples = load("foundation_literacy_contrastive_train_v1.jsonl")
    assert len(examples)==56
    assert len({r["id"] for r in examples})==56
    expected = {key for key,u in units.items() if u["stage"] in {"F1","F2","F3","F4","K0","K1"}}
    assert {r["lesson_id"] for r in examples}==expected
    pairs=defaultdict(list)
    for row in examples:
        u=units[row["lesson_id"]]
        assert row["stage"]==u["stage"]
        assert row["school_grade_targets"]==u["school_grade_targets"]
        assert row["grade_alignment_verified"] is False
        assert row["split"]=="train_guided"
        assert row["approved_for_neural_training"] is False
        assert row["prompt"].strip() and row["teacher_answer"].strip()
        pairs[row["pair_id"]].append(row)
    assert len(pairs)==28
    assert all(len(v)==2 and v[0]["lesson_id"]==v[1]["lesson_id"] and v[0]["teacher_answer"]!=v[1]["teacher_answer"] for v in pairs.values())

def test_foundation_contrasts_have_no_public_dev_overlap():
    records=load("contrastive_train_v1.jsonl")+load("foundation_literacy_contrastive_train_v1.jsonl")
    for group in GROUPS:
        for suffix in ("guided_train","independent_train","public_development_no_answers"):
            records+=load(group+"_"+suffix+".jsonl")
    # Case is the target variable in COPY/REVERSE/letter-identity contrasts.
    # Do not erase it and call opposite verified TRAIN cases duplicate questions.
    prompts=[r["prompt"].strip() for r in records]
    assert len(prompts)==len(set(prompts))
    folded=defaultdict(list)
    for row in records:
        folded[row["prompt"].strip().casefold()].append(row)
    for group in folded.values():
        if len(group)>1:
            assert all(r["split"]=="train_guided" for r in group)
            assert len({r.get("pair_id") for r in group})==1
            assert group[0].get("pair_id")
            assert len({r["teacher_answer"] for r in group})==len(group)
