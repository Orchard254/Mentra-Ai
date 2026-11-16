import pytest
import torch

from mentra.artifacts.language import restore_model, save, load, weights_digest
from mentra.data.lessons import Exercise
from mentra.inference.student import Student, problem_prompt
from mentra.tokenization.bpe import ByteBPE
from mentra.training.exercises import supervised, guided_supervision_for, first_token_weight_for_example
from test_lesson_data import record
from test_student import small_options


def test_answer_only_gradients_and_native_restore(tmp_path):
    tokenizer = ByteBPE((), (("fixture", "0" * 64),))
    student = Student(small_options(), tokenizer)
    exercise = Exercise.parse(record(), "train")
    x, y = supervised(exercise, tokenizer, 256)
    boundary = len(tokenizer.encode(problem_prompt(exercise.problem)))
    assert (y[:boundary] == 0).all()
    assert y[boundary:].tolist() == [*tokenizer.encode("a"), 2]
    before = weights_digest(student.model)
    metric = student.session.update([(x[None], y[None])])
    assert metric["labels"] == 2
    assert weights_digest(student.model) != before
    state = student.session.snapshot(step=1, history=[metric], sources={})
    path = save(state, tmp_path)
    recovered = load(path)
    assert weights_digest(restore_model(recovered)) == weights_digest(student.model)
    restored = Student(small_options(), tokenizer, origin=recovered, exact=True)
    assert restored.session.optimizer_steps == 1
    assert restored.respond("Copy a", limit=2) == student.respond("Copy a", limit=2)


@pytest.mark.parametrize("partition", ["validation", "transfer", "examination", "diagnostic"])
def test_nontraining_labels_are_rejected(partition):
    with pytest.raises(ValueError, match="only verified"):
        supervised(Exercise.parse(record(), partition), ByteBPE((), (("fixture", "0" * 64),)), 256)


def test_continuation_keeps_weights_and_rejects_tokenizer():
    tokenizer = ByteBPE((), (("fixture", "0" * 64),))
    student = Student(small_options(), tokenizer)
    state = student.session.snapshot(step=0, history=[], sources={})
    child = Student(small_options(seed=3), tokenizer, origin=state)
    assert weights_digest(student.model) == weights_digest(child.model)
    with pytest.raises(ValueError, match="tokenizer"):
        Student(small_options(), ByteBPE((), (("other", "1" * 64),)), origin=state)


def test_decision_weight_is_only_applied_to_current_skill_not_replay():
    cfg = {"decision_token_weight": 16.0}
    assert first_token_weight_for_example(cfg, replay=False) == 16.0
    assert first_token_weight_for_example(cfg, replay=True) == 1.0
    assert first_token_weight_for_example({}, replay=False) == 1.0
    assert first_token_weight_for_example({}, replay=True) == 1.0


def test_attempt_first_and_teach_first_have_distinct_predeclared_exposures():
    assert [guided_supervision_for("attempt-first", i) for i in range(1, 9)] == [
        False, False, False, True, False, False, False, True
    ]
    assert [guided_supervision_for("teach-first", i) for i in range(1, 9)] == [
        True, True, True, False, True, True, True, False
    ]
    with pytest.raises(ValueError, match="invalid teaching method"):
        guided_supervision_for("invalid", 1)
    with pytest.raises(ValueError, match="invalid teaching method"):
        guided_supervision_for("attempt-first", 0)
