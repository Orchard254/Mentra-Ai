import copy

import pytest

from mentra.data.lessons import Exercise, check_leakage, validate_manifest


def record(identity="a", partition="train"):
    return {"id": identity, "skill": "copy", "problem": "Copy " + identity, "answer": identity,
            "evaluator": "exact", "explanation": "Preserve order", "hints": [{"level": 1, "text": "Look carefully"}],
            "worked_steps": ["Read", "Write"], "difficulty": 1, "family": "identity",
            "template": partition, "generation_group": partition, "source_group": partition,
            "language": "en", "subject": "symbols",
            "provenance": {"source": "original fixture", "license": "CC0", "verified": True, "authorized": True}}


def test_partition_duplicates_and_groups_fail():
    a = Exercise.parse(record(), "train")
    b = record("b", "transfer")
    b["problem"] = "Copy a!"
    with pytest.raises(ValueError, match="duplicate"):
        check_leakage([a, Exercise.parse(b, "transfer")])
    b["problem"] = "different"
    b["template"] = "train"
    with pytest.raises(ValueError, match="leakage"):
        check_leakage([a, Exercise.parse(b, "transfer")])


@pytest.mark.parametrize("key,value", [("answer", ""), ("evaluator", "secret"), ("hints", [{"level": 7, "text": "x"}]),
                                      ("extra", True), ("provenance", {})])
def test_invalid_records(key, value):
    obj = copy.deepcopy(record())
    obj[key] = value
    with pytest.raises(ValueError):
        Exercise.parse(obj, "train")


def test_malformed_manifest():
    with pytest.raises(ValueError, match="fields"):
        validate_manifest({"schema": "unsupported"})
