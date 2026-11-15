import json
from dataclasses import replace

import pytest
import torch

from mentra.artifacts.language import weights_digest
from mentra.data.exercise_fixtures import write_fixtures
from mentra.data.inventory import inventory
from mentra.data.lessons import Lesson
from mentra.evaluation.exercises import assess
from mentra.inference.student import Student
from mentra.tokenization.bpe import ByteBPE
from test_student import small_options


@pytest.mark.parametrize("change", [
    {"schema": "unknown"}, {"version": 2}, {"modality": "image"},
    {"prerequisites": ["copy"]}, {"data": {"train": "../escape.jsonl"}},
    {"provenance": {"source": "x", "license": "x", "verified": False, "authorized": True}}
])
def test_invalid_external_manifest_fails(tmp_path, change):
    a, _, _ = write_fixtures(tmp_path / "fixtures")
    value = json.loads(a.read_text())
    value.update(change)
    a.write_text(json.dumps(value))
    with pytest.raises((ValueError, FileNotFoundError)):
        Lesson.load(a)


def test_real_inventory_partial_counts_and_invalid_records(tmp_path):
    a, _, _ = write_fixtures(tmp_path / "fixtures")
    (a.parent / "examination.jsonl").unlink()
    row = inventory(a)["lessons"][0]
    assert row["status"] == "missing" and row["counts"]["train"] == 2 and row["checksum"]
    with (a.parent / "train.jsonl").open("a") as handle:
        handle.write("{}\n")
    row = inventory(a)["lessons"][0]
    assert row["status"] == "invalid" and not row["loadable"]


def test_evaluator_cannot_substitute_neural_prediction(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    a, _, _ = write_fixtures(tmp_path / "fixtures")
    exercise = Lesson.load(a).split("transfer")[0]
    student = Student(small_options(), ByteBPE((), (("fixture", "0" * 64),)))
    expected = student.respond(exercise.problem, limit=2)
    # Changing the key or making the grader always say yes cannot alter neural output.
    monkeypatch.setattr("mentra.evaluation.exercises.grade", lambda *args: True)
    result = assess(student, (replace(exercise, answer="SECRET CORRECT ANSWER"),), limit=2)
    assert result["raw"][0]["response"] == expected
    assert "SECRET CORRECT ANSWER" not in expected["prompt"]


def test_model_dimensions_and_nonfinite_loss_rejected(monkeypatch):
    tokenizer = ByteBPE((), (("fixture", "0" * 64),))
    student = Student(small_options(), tokenizer)
    state = student.session.snapshot(step=0, history=[], sources={})
    options = small_options()
    options = replace(options, model={**options.model, "d_model": 32})
    with pytest.raises(ValueError, match="shape"):
        Student(options, tokenizer, origin=state)
    initial = weights_digest(student.model)
    monkeypatch.setattr(student.model, "forward", lambda *args: (None, torch.tensor(float("nan"))))
    with pytest.raises(RuntimeError, match="nonfinite"):
        student.session.update([(torch.tensor([[1, 5]]), torch.tensor([[5, 2]]))])
    assert weights_digest(student.model) == initial


def test_expanded_draft_inventory_counts_files_without_authorizing_them(tmp_path):
    card = {"id": "one", "objective": "Example", "skill": "example", "school_grade_targets": ["G1"],
            "stage": "stage", "subject": "subject", "prerequisites": []}
    banks = {"cards": [card], "guided": [{"lesson_id": "one"}], "attempts": [],
             "unanswered": [{"lesson_id": "one"}], "extra": [{"lesson_id": "one"}],
             "diagnostic": [{"lesson_id": "one"}]}
    for name, rows in banks.items():
        (tmp_path / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    path = tmp_path / "manifest.json"
    pack = {"schema_version": "mentra.attempt_first.pack.v1", "counts": {"training_exercises": 9999},
            "content_files": {"lesson_cards": "cards.jsonl", "guided_train": "guided.jsonl",
                "independent_attempt_train": "attempts.jsonl", "public_development_unanswered": "unanswered.jsonl",
                "additional_train_banks": ["extra.jsonl"], "public_scored_diagnostic_banks": ["diagnostic.jsonl"]}}
    path.write_text(json.dumps(pack))
    result = inventory(path)
    row = result["lessons"][0]
    assert row["counts"] == {"train": 2, "diagnostic": 1, "validation": 0, "transfer": 0, "examination": 0}
    assert not row["loadable"] and row["status"] == "partial" and result["ready"] == 0
