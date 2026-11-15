"""Strategy learning: schema, coaching, blind transfer, and real-training target isolation."""
from __future__ import annotations

import json

import pytest

from mentra.curriculum.coaching import coach, guidance
from mentra.curriculum.strategies import parse_strategy, strategy_gate_reasons
from mentra.data.lessons import Lesson
from mentra.data.strategy_fixtures import write_strategy_fixtures
from mentra.evaluation.exercises import assess, aggregate
from mentra.training.exercises import supervised


@pytest.fixture()
def lesson(tmp_path):
    return Lesson.load(write_strategy_fixtures(tmp_path / "lesson"))


def test_complete_strategy_lesson_with_two_targets_everywhere(lesson):
    assert lesson.manifest["engineering_only"] is True
    assert len(lesson.exercises) == 40
    assert all(e.strategy is not None for e in lesson.exercises)
    for split in ("train", "diagnostic", "validation", "transfer", "examination"):
        group = lesson.split(split)
        assert len(group) == 8
        assert {e.strategy.target for e in group} == {"solution", "strategy"}
        assert {e.strategy.id for e in group} == {"compare-test-predict"}


def test_guided_steps_only_after_attempt(lesson):
    exercise = lesson.split("train")[0]
    assert guidance(exercise, 0) == ""
    assert "Discovery notice:" not in guidance(exercise, 1)
    assert "Discovery notice:" in guidance(exercise, 2)
    assert "Discovery apply:" not in guidance(exercise, 2)
    assert all("Discovery " + phase + ":" in guidance(exercise, 3)
               for phase in ("notice", "compare", "hypothesize", "verify", "apply"))
    assert "Verified worked answer:" not in guidance(exercise, 3)
    assert exercise.answer in guidance(exercise, 4)


def test_strategy_explanations_validate_structure(lesson):
    exercise = lesson.split("train")[0]
    obj = {
        "id": exercise.strategy.id, "target": "strategy",
        "steps": [{"phase": p, "text": t} for p, t in exercise.strategy.steps],
        "review_phase": "compare",
    }
    assert parse_strategy(obj).target == "strategy"
    with pytest.raises(ValueError, match="order"):
        parse_strategy({**obj, "steps": list(reversed(obj["steps"]))})
    with pytest.raises(ValueError, match="target"):
        parse_strategy({**obj, "target": "hidden-chain-of-thought"})


def test_blind_assessment_records_two_independent_targets_without_teacher_help(lesson):
    class FakeStudent:
        def __init__(self):
            self.calls = []

        def respond(self, problem, *, assistance="", limit):
            self.calls.append((problem, assistance))
            return {"continuation": "", "terminated": True, "token_ids": []}

    student = FakeStudent()
    result = assess(student, lesson.split("transfer"), limit=24)
    assert result["count"] == 8 and result["accuracy"] == 0
    assert result["by_learning_target"]["solution"]["count"] == 4
    assert result["by_learning_target"]["strategy"]["count"] == 4
    assert all(assistance == "" for _, assistance in student.calls)
    assert all("teacher_answer" not in row for row in result["raw"])


def test_teacher_review_phase_is_not_falsely_inferred_from_student_error(lesson):
    class WrongStudent:
        def respond(self, problem, *, assistance="", limit):
            return {"continuation": "no", "terminated": True, "token_ids": []}
    result = coach(WrongStudent(), lesson.split("train")[:1],
                   lesson.manifest["hint_policy"], limit=24)
    events = result["traces"][0]["events"]
    assert events[0]["event"] == "attempt" and events[0]["phase"] == "first_independent"
    assert any(e["event"] == "feedback" and e.get("review_source") ==
               "teacher_annotation_not_neural_diagnosis" for e in events)
    assert any(e["event"] == "guidance" and "Discovery notice" in e["text"] for e in events)


def test_strategy_threshold_cannot_be_hidden_by_perfect_solution_score(lesson):
    contract = lesson.manifest["strategy_learning"]
    good = {"count": 4, "accuracy": 1.0}
    bad = {"count": 4, "accuracy": 0.0}
    assessments = {
        "transfer": {"by_learning_target": {"solution": good, "strategy": bad}},
        "examination": {"by_learning_target": {"solution": good, "strategy": good}},
    }
    assert strategy_gate_reasons(contract, assessments) == [
        "transfer strategy strategy-learning threshold not met"
    ]
    assert strategy_gate_reasons(contract, {
        "transfer": {"by_learning_target": {"solution": good, "strategy": good}},
        "examination": {"by_learning_target": {"solution": good, "strategy": good}},
    }) == []
    assert "transfer strategy strategy-learning threshold not met" in (
        strategy_gate_reasons(contract, {"transfer": {"by_learning_target": {"solution": good}}})
    )


def test_training_masks_teacher_explanations_and_answer_keys(lesson):
    class ByteTokenizer:
        @staticmethod
        def encode(text):
            return list(text.encode("utf-8"))

    for target in ("solution", "strategy"):
        exercise = next(e for e in lesson.split("train") if e.strategy.target == target)
        assistance = guidance(exercise, 3)
        x, y = supervised(exercise, ByteTokenizer(), 512, assistance=assistance)
        expected = list(exercise.answer.encode("utf-8")) + [2]
        assert y[y != 0].tolist() == expected
        assert len(x) == len(y)


def test_missing_target_or_cross_split_leakage_rejected(tmp_path):
    path = write_strategy_fixtures(tmp_path / "lesson")
    transfer = path.parent / "transfer.jsonl"
    records = [json.loads(line) for line in transfer.read_text().splitlines()]
    records = [r for r in records if r["strategy"]["target"] == "solution"]
    transfer.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(ValueError, match="missing solution or strategy"):
        Lesson.load(path)
    train = path.parent / "train.jsonl"
    original = json.loads(train.read_text().splitlines()[0])
    records[0]["problem"] = original["problem"]
    records.append({**original, "id": "cross-split-leak", "template": "cross/transfer",
                    "generation_group": "cross/transfer", "source_group": "cross/transfer"})
    transfer.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(ValueError, match="cross-partition duplicate"):
        Lesson.load(path)


def test_plain_legacy_exercises_keep_solution_target():
    result = aggregate([{"family": "old", "template": "old", "correct": True},
                        {"family": "old", "template": "old", "correct": False}])
    assert result["by_learning_target"] == {"solution": {"count": 2, "accuracy": .5}}
    assert result["by_strategy_id"] == {}
