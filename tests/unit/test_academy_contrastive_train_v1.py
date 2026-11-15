"""Validate authored contrastive TRAIN-only pairs; never train from this test."""
import json
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "data/curricula/academy_materials_v1"
GROUPS = ("foundation", "early_literacy", "advanced_language")

def rows(name):
    return [json.loads(line) for line in (BASE / name).read_text(encoding="utf-8").splitlines() if line.strip()]

def test_contrastive_pack_is_bounded_and_prerequisite_labeled():
    units = {u["id"]: u for u in rows("units.jsonl")}
    material = rows("contrastive_train_v1.jsonl")
    assert len(material) == 42
    assert len({item["id"] for item in material}) == len(material)
    pairs = defaultdict(list)
    for item in material:
        unit = units[item["lesson_id"]]
        assert item["stage"] == unit["stage"]
        assert item["school_grade_targets"] == unit["school_grade_targets"]
        assert item["grade_alignment_verified"] is False
        assert item["split"] == "train_guided"
        assert item["approved_for_neural_training"] is False
        assert item["prompt"].strip() and item["teacher_answer"].strip()
        assert item["source"] == "original_Mentra_contrastive_authoring"
        pairs[item["pair_id"]].append(item)
    assert len(pairs) == 21
    for examples in pairs.values():
        assert len(examples) == 2
        assert examples[0]["lesson_id"] == examples[1]["lesson_id"]
        assert examples[0]["teacher_answer"] != examples[1]["teacher_answer"]

def test_contrasts_do_not_copy_public_development_or_existing_practice():
    existing = []
    for group in GROUPS:
        for suffix in ("guided_train", "independent_train", "public_development_no_answers"):
            existing += rows(group + "_" + suffix + ".jsonl")
    new = rows("contrastive_train_v1.jsonl")
    prompts = [record["prompt"].strip().casefold() for record in existing + new]
    assert len(prompts) == len(set(prompts))
    assert all(record["split"] == "train_guided" for record in new)
    assert all(record["approved_for_neural_training"] is False for record in new)

def test_unknown_false_true_and_ambiguous_are_not_conflated():
    material = rows("contrastive_train_v1.jsonl")
    unknown = [r for r in material if r["lesson_id"] == "K2-06"]
    assert len(unknown) == 8
    assert {"YES", "NO", "NOT STATED"} <= {r["teacher_answer"] for r in unknown}
    ambiguity = [r for r in material if r["lesson_id"] == "P1-04"]
    assert len(ambiguity) == 4
    assert sum(r["teacher_answer"] == "NOT STATED" for r in ambiguity) == 2
    conditional = [r for r in material if r["lesson_id"] == "P2-06"]
    assert len(conditional) == 4
    assert {r["teacher_answer"] for r in conditional} == {"YES", "NO"}
