import pytest

from mentra.data.lessons import Exercise
from mentra.memory.continual import retention_gate
from mentra.training.exercises import supervised
from mentra.tokenization.bpe import ByteBPE
from test_lesson_data import record


def test_forgetting_detected():
    before = {"copy": {"accuracy": 1., "count": 2, "dataset_sha256": "same"}}
    after = {"copy": {"accuracy": .5, "count": 2, "dataset_sha256": "same"}}
    assert retention_gate(before, after, minimum=.8, max_drop=.1) == ["retention failed: copy"]
    assert retention_gate(before, {}, minimum=.8, max_drop=.1)


def test_protected_replay_is_not_supervised():
    with pytest.raises(ValueError):
        supervised(Exercise.parse(record(), "examination"), ByteBPE((), (("x", "0" * 64),)), 256)
