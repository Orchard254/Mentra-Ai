"""Data integrity and answer alignment for the fresh Academy pilot."""
import importlib.util
from pathlib import Path

import pytest

from mentra.tokenization.bpe import ByteBPE

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/train_academy_pilot.py"
SPEC = importlib.util.spec_from_file_location("fresh_academy_pilot", SCRIPT)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


def test_real_academy_data_and_balanced_counterfactuals():
    train, diagnostic, receipts = pilot.dataset()
    assert len(train) == 30
    assert len(diagnostic) == 32
    assert len(receipts) == 4
    assert not {r["problem"] for r in train} & {r["problem"] for r in diagnostic}
    groups = {}
    for row in diagnostic:
        a, av, b, bv, query = pilot.mapping(row["problem"])
        assert row["answer"] == {a: av, b: bv}[query]
        groups.setdefault(row["pair"], []).append(row["answer"])
    assert all(len(v) == 2 and len(set(v)) == 2 for v in groups.values())


def test_supervision_is_shifted_masked_and_train_only():
    tokenizer = ByteBPE((), (("fixture", "hash"),))
    row = {"split": "train", "problem": "Map A=red, B=blue. Output for A?",
           "answer": "red"}
    x, y = pilot.supervised(row, tokenizer, 1024)
    target = y[y != 0].tolist()
    assert target == [*tokenizer.encode("red"), 2]
    assert x[-3:].tolist() == tokenizer.encode("red")
    with pytest.raises(ValueError, match="prohibited"):
        pilot.supervised({**row, "split": "public_diagnostic"}, tokenizer, 1024)
    with pytest.raises(ValueError, match="context"):
        pilot.supervised(row, tokenizer, 4)


def test_incorrect_label_and_ambiguous_mapping_fail():
    with pytest.raises(ValueError, match="incorrect Academy label"):
        pilot.checked({"lesson_id": "F1-01", "id": "bad", "split": "train",
                       "student_first_attempt": {"prompt": "Map A=red, B=blue. Output for A?"},
                       "teacher_only": {"expected_answer": "blue"}}, "train")
    with pytest.raises(ValueError, match="ambiguous"):
        pilot.mapping("Map A=red, A=blue. Output for A?")


def test_constant_answer_cannot_pass_paired_diagnostic():
    class ConstantStudent:
        def respond(self, problem, limit):
            return {"continuation": "red0", "terminated": True}

    _, diagnostic, _ = pilot.dataset()
    result = pilot.assess(ConstantStudent(), diagnostic)
    assert result["paired_accuracy"] == 0
    assert result["accuracy"] == result["constant_answer_baseline"]
    assert result["distinct_outputs"] == 1


def test_correct_but_unterminated_answers_are_not_accepted():
    class UnterminatedStudent:
        def respond(self, problem, limit):
            a, av, b, bv, query = pilot.mapping(problem)
            return {"continuation": {a: av, b: bv}[query], "terminated": False}

    _, diagnostic, _ = pilot.dataset()
    result = pilot.assess(UnterminatedStudent(), diagnostic)
    assert result["accuracy"] == 0
    assert result["terminated"] == 0
