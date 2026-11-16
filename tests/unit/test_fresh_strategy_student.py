"""Fresh V2 strategy student: independent initialization and teacher/evaluation isolation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mentra.data.lessons import Lesson
from mentra.training.exercises import supervised

from scripts.start_fresh_strategy_student import (
    Plan, build_lesson, execute, model_config, pattern,
)


def test_fresh_study_has_many_different_explanatory_practice_cases(tmp_path):
    path = build_lesson(tmp_path / "lesson", Plan(steps=8, train_cases=5))
    lesson = Lesson.load(path)
    assert len(lesson.split("train")) == 30
    assert len(lesson.split("transfer")) == 36
    assert {e.strategy.target for e in lesson.split("train")} == {"solution", "strategy"}
    assert {e.family for e in lesson.split("train")} == {
        "add-solution", "add-select", "add-measure",
        "multiply-solution", "multiply-select", "multiply-measure",
    }
    assert all(e.partition == "train" for e in lesson.split("train"))
    assert not set(e.problem for e in lesson.split("train")) & set(
        e.problem for e in lesson.split("transfer")
    )


def test_numeric_rules_and_labels_are_verified_independently(tmp_path):
    path = build_lesson(tmp_path / "lesson", Plan(steps=5, train_cases=4))
    lesson = Lesson.load(path)
    for split_idx, partition in enumerate(("train", "diagnostic", "validation", "transfer", "examination")):
        for family in ("add", "multiply"):
            for index in range(4):
                series, expected, method, amount = pattern(family, split_idx, index)
                subset = [e for e in lesson.split(partition) if
                          e.id.endswith(f"/{index}") and e.family.startswith(family + "-")]
                assert len(subset) == 3
                assert next(e.answer for e in subset if e.family.endswith("-solution")) == str(expected)
                assert next(e.answer for e in subset if e.family.endswith("-select")) == method
                assert next(e.answer for e in subset if e.family.endswith("-measure")) == str(amount)
                if family == "add":
                    assert {series[i+1] - series[i] for i in range(3)} == {amount}
                else:
                    assert {series[i+1] // series[i] for i in range(3)} == {amount}


def test_prepare_only_creates_no_weights(tmp_path):
    out = tmp_path / "fresh"
    summary = execute(out, Plan(steps=3, train_cases=2),
                      prepare_only=True, resume=False, stop_after=None)
    assert summary["status"].startswith("lesson preparation only")
    assert summary["train_count"] == 12
    assert not list(out.rglob("*.pt"))
    assert (out / "launch.json").is_file()


def test_run_refuses_to_overwrite_directory_or_retrain_preparation(tmp_path):
    out = tmp_path / "original"
    plan = Plan(steps=2, train_cases=2)
    execute(out, plan, prepare_only=True, resume=False, stop_after=None)
    with pytest.raises(ValueError, match="already exists"):
        execute(out, plan, prepare_only=False, resume=False, stop_after=None)
    with pytest.raises(ValueError, match="preparation-only"):
        execute(out, plan, prepare_only=False, resume=True, stop_after=None)


def test_validated_research_shapes_and_invalid_plans():
    assert model_config(Plan(width=96, layers=3))["n_heads"] == 4
    with pytest.raises(ValueError, match="train_cases"):
        Plan(train_cases=1).validate()
    with pytest.raises(ValueError, match="shape"):
        Plan(width=70).validate()
    with pytest.raises(ValueError, match="learning rate"):
        Plan(learning_rate=0).validate()


def test_explanation_is_guidance_not_supervised_target(tmp_path):
    from mentra.curriculum.coaching import guidance
    from mentra.tokenization.bpe import ByteBPE
    path = build_lesson(tmp_path / "lesson", Plan(steps=4, train_cases=2))
    lesson = Lesson.load(path)
    tok = ByteBPE((), tuple((e.id, e.fingerprint) for e in lesson.split("train")))
    for e in lesson.split("train"):
        x, y = supervised(e, tok, 512, assistance=guidance(e, 3))
        assert y[y != 0].tolist() == tok.encode(e.answer) + [2]
        assert "Discovery" not in e.problem


def test_resume_fails_closed_on_missing_launch_or_changed_root(tmp_path):
    with pytest.raises(ValueError, match="launch.json"):
        execute(tmp_path / "unknown", Plan(), prepare_only=False, resume=True, stop_after=None)
    invalid = tmp_path / "invalid"
    invalid.mkdir()
    (invalid / "launch.json").write_text(json.dumps({
        "plan": vars(Plan()), "manifest": str(invalid / "lesson.json"),
        "initial": str(invalid / "step-0.pt"), "initial_sha256": "0" * 64,
        "prepare_only": False,
    }))
    with pytest.raises(ValueError, match="root checkpoint missing"):
        execute(invalid, Plan(), prepare_only=False, resume=True, stop_after=None)
