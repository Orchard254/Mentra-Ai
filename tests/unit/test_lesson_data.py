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


def test_related_records_are_grouped_before_reproducible_split():
    from mentra.data.partitioning import grouped_split
    records = [record(str(i), str(i)) for i in range(12)]
    records[1]["template"] = records[0]["template"]
    result = grouped_split(records, seed=7)
    repeated = grouped_split(list(reversed(records)), seed=7)
    assert result == repeated
    assert result["assignments"]["0"] == result["assignments"]["1"]
    assert all(result["partitions"].values())
    with pytest.raises(ValueError, match="five independent"):
        grouped_split([record()], seed=7)


def test_symbol_operators_are_not_erased_by_duplicate_detection():
    a, b = record("a", "train"), record("b", "transfer")
    a["problem"], a["answer"] = "Copy +", "+"
    b["problem"], b["answer"] = "Copy -", "-"
    check_leakage([Exercise.parse(a, "train"), Exercise.parse(b, "transfer")])
