"""Source-exact integration tests for the owner-provided reasoning-primitives pack."""
from __future__ import annotations

import json
from collections import Counter

import pytest

from mentra.data.lessons import Lesson, PARTITIONS, check_leakage
from scripts.start_fresh_strategy_student import Plan
from scripts.import_reasoning_primitives import (
    DATASET, STAGES, balanced_select, build_stage, exercise, prepare, verified_source,
)


@pytest.fixture(scope="module")
def verified():
    return verified_source(DATASET)


def test_source_manifest_hashes_and_independent_answers(verified):
    manifest, hashes, data = verified
    assert manifest["version"] == "0.1.0"
    assert len(hashes) == 8
    assert [sum(map(len, data[split].values()))
            for split in ("train", "dev", "test_length")] == [23999, 2401, 2400]
    assert set(data["test_length"]) == set(STAGES)
    for stage in STAGES:
        assert all(r["level"] == 4 for r in data["test_length"][stage])
        assert all(r["level"] <= 3 for split in ("train", "dev")
                   for r in data[split][stage])


def test_balanced_sampling_is_deterministic_and_does_not_touch_test(verified):
    _, _, data = verified
    for stage in STAGES:
        first = balanced_select(data["train"][stage], 30, 42, stage)
        second = balanced_select(data["train"][stage], 30, 42, stage)
        dev = balanced_select(data["dev"][stage], 80, 42, stage)
        assert [r["id"] for r in first] == [r["id"] for r in second]
        assert len({r["id"] for r in first + dev}) == 110
        assert not ({r["id"] for r in first + dev} &
                    {r["id"] for r in data["test_length"][stage]})
        assert set(r["level"] for r in first) == {1, 2, 3}
        if stage == "same_different":
            assert Counter(r["answer"] for r in first) == {"SAME": 15, "DIFFERENT": 15}
            assert Counter(r["answer"] for r in dev) == {"SAME": 40, "DIFFERENT": 40}


def test_native_lesson_conversion_preserves_prompts_answers_and_boundaries(tmp_path, verified):
    _, _, data = verified
    plan = Plan(steps=2, train_cases=30, width=32, layers=1)
    previous, lessons = None, []
    for stage in STAGES:
        train = balanced_select(data["train"][stage], 30, 42, stage)
        dev = balanced_select(data["dev"][stage], 80, 42, stage)
        path = build_stage(tmp_path / stage, stage, previous,
                           train=train, dev=dev, plan=plan)
        lesson = Lesson.load(path)
        assert lesson.manifest["engineering_only"] is True
        assert lesson.manifest["replay"]["fraction"] == .4
        assert lesson.manifest["graduation"]["max_retention_drop"] == .10
        required_families = (
            {"identity-SAME", "identity-DIFFERENT"} if stage == "same_different"
            else {"level-1", "level-2", "level-3"}
        )
        assert set(lesson.manifest["graduation"]["per_family"]) == required_families
        assert lesson.manifest["prerequisites"] == (
            [f"primitive-{previous}"] if previous else []
        )
        assert [len(lesson.split(part)) for part in PARTITIONS] == [30, 8, 24, 24, 24]
        source = {r["id"]: r for r in train + dev}
        for row in lesson.exercises:
            original = source[row.id.rsplit("/", 1)[-1]]
            assert row.problem == original["prompt"]
            assert row.answer == original["answer"]
            assert row.difficulty == original["level"]
            assert row.partition != "test_length"
            assert row.evaluator == ("numeric" if stage == "quantity" else "exact")
        if stage == "quantity":
            for partition in ("transfer", "examination"):
                assert Counter(e.family for e in lesson.split(partition))["level-1"] == 1
        if stage == "same_different":
            for partition in ("train", "diagnostic", "validation", "transfer", "examination"):
                rows = lesson.split(partition)
                assert abs(sum(e.answer == "SAME" for e in rows) -
                           sum(e.answer == "DIFFERENT" for e in rows)) <= 1
        lessons.append(lesson)
        previous = stage
    check_leakage([e for lesson in lessons for e in lesson.exercises])


def test_prepare_only_creates_six_immutable_lessons_but_no_weights(tmp_path):
    out = tmp_path / "preview"
    result = prepare(out, Plan(steps=2, train_cases=30, width=32, layers=1),
                     source=None, prepare_only=True,
                     train_per_stage=30, dev_per_stage=80)
    assert result["prepare_only"] is True
    assert [row["stage"] for row in result["lessons"]] == list(STAGES)
    assert len(result["selected"]) == 6
    assert all(row["unused_length_test"] == 400 for row in result["selected"].values())
    assert not list(out.rglob("*.pt"))
    assert not (out / "lineage").exists()
    assert json.loads((out / "launch.json").read_text())["source_hashes"]


def test_training_without_accepted_counting_parent_fails_before_output(tmp_path):
    out = tmp_path / "not_started"
    with pytest.raises(ValueError, match="must continue from"):
        prepare(out, Plan(steps=2, train_cases=30, width=32, layers=1),
                source=None, prepare_only=False, train_per_stage=30, dev_per_stage=80)
    assert not out.exists()


def test_checksum_tampering_fails_closed_before_any_conversion(tmp_path):
    broken = tmp_path / "broken"
    (broken / "metadata").mkdir(parents=True)
    (broken / "manifest.json").write_bytes((DATASET / "manifest.json").read_bytes())
    (broken / "metadata" / "sha256_manifest.json").write_bytes(
        (DATASET / "metadata" / "sha256_manifest.json").read_bytes())
    with pytest.raises(ValueError, match="checksum mismatch"):
        verified_source(broken)
