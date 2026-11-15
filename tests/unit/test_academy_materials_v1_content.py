"""Validate all first-release authored curriculum cards without model training."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "data/curricula/academy_materials_v1"
GROUPS = ("foundation", "early_literacy", "advanced_language")
STAGES = {"F1","F2","F3","F4","K0","K1","K2","P1","P2","P3"}

def rows(name):
    return [json.loads(x) for x in (BASE / name).read_text(encoding="utf-8").splitlines() if x.strip()]

def test_all_competencies_have_complete_first_draft_materials():
    units = {x["id"]: x for x in rows("units.jsonl")}
    lessons = [x for g in GROUPS for x in rows(g + "_lessons.jsonl")]
    assert len(units) == len(lessons) == 53
    assert len({x["id"] for x in lessons}) == 53
    assert set(x["stage"] for x in lessons) == STAGES
    for x in lessons:
        assert x["id"] in units
        assert x["prerequisites"] == units[x["id"]]["prerequisites"]
        assert x["teacher_explanation"].strip() and x["alternative_explanation"].strip()
        assert len(x["worked_examples"]) == 2
        assert all(e["prompt"].strip() and (e.get("answer") or e.get("example_answer")) for e in x["worked_examples"])
        assert x["training_approved"] is False

def test_answer_banks_stay_out_of_public_development():
    lesson_ids = {x["id"] for g in GROUPS for x in rows(g + "_lessons.jsonl")}
    train = []
    dev = []
    for g in GROUPS:
        train.extend(rows(g + "_guided_train.jsonl"))
        train.extend(rows(g + "_independent_train.jsonl"))
        dev.extend(rows(g + "_public_development_no_answers.jsonl"))
    assert len(train) == 212
    assert len(dev) == 106
    prompts = [x["prompt"].casefold().strip() for x in train + dev]
    assert len(set(prompts)) == len(prompts)
    for x in train:
        assert x["lesson_id"] in lesson_ids
        assert x["approved_for_neural_training"] is False
        assert (x.get("teacher_answer") or x.get("teacher_example_answer"))
    for x in dev:
        assert x["lesson_id"] in lesson_ids
        assert x["answer_key_published"] is False
        assert not any(key in x for key in ("answer", "teacher_answer", "teacher_example_answer", "expected", "target"))
        assert x["is_sealed_exam"] is False

def test_composition_examples_are_not_exclusive_exact_answers():
    composition = [x for x in rows("advanced_language_lessons.jsonl") if x["stage"] == "P3"]
    assert len(composition) == 6
    assert all(x["scoring_mode"] == "rubric_sample_not_unique_answer" for x in composition)
    assert all(x["teacher_review_required"] is True for x in composition)
    assert all(x["training_approved"] is False for x in composition)
