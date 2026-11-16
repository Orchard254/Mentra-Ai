"""Source-exact integration tests for the owner-provided reasoning-primitives pack."""
from __future__ import annotations

import json
from pathlib import Path
from collections import Counter

import pytest

from mentra.data.lessons import Lesson, PARTITIONS, check_leakage, problem_signature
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
        assert lesson.manifest["training"].get("decision_token_weight", 1.0) == (
            16.0 if stage == "same_different" else 1.0
        )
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


def test_retry_excludes_only_consumed_stage_evaluations(tmp_path):
    """A rejected first skill burns its DEV prompts, not unattempted lessons."""
    plan = Plan(steps=2, train_cases=30, width=32, layers=1)
    first = tmp_path / "rejected_attempt"
    previous = prepare(first, plan, source=None, prepare_only=True,
                       train_per_stage=30, dev_per_stage=80)
    attempted = first / "runs" / "same_different"
    attempted.mkdir(parents=True)
    (attempted / "contract.json").write_text("{}", encoding="utf-8")

    second = prepare(tmp_path / "fresh_retry", plan, source=None, prepare_only=True,
                     train_per_stage=120, dev_per_stage=80,
                     exclude_dev_from=(first,))
    assert second["excluded_dev_counts"]["same_different"] == 80
    assert second["excluded_dev_counts"]["quantity"] == 0
    assert {s: len(second["selected"][s]["train"]) for s in STAGES} == {
        stage: 120 for stage in STAGES
    }
    for stage in STAGES:
        old_dev = set(previous["selected"][stage]["dev"])
        new_dev = set(second["selected"][stage]["dev"])
        if stage == "same_different":
            assert not (old_dev & new_dev)
        else:
            # The old run never attempted this stage, so its public DEV
            # items are neither burned nor accidentally exhausted.
            assert old_dev == new_dev
    assert (tmp_path / "fresh_retry" / "launch.json").is_file()


def test_earlier_attempt_source_is_integrity_checked(tmp_path):
    """Refuse a fabricated or unrelated earlier launch before creating data."""
    plan = Plan(steps=2, train_cases=30, width=32, layers=1)
    old = tmp_path / "corrupt"
    old.mkdir()
    (old / "launch.json").write_text(
        json.dumps({"schema": "wrong", "selected": {}}), encoding="utf-8")
    out = tmp_path / "new"
    with pytest.raises(ValueError, match="not the same verified dataset"):
        prepare(out, plan, source=None, prepare_only=True,
                train_per_stage=120, dev_per_stage=80, exclude_dev_from=(old,))
    assert not out.exists()


def test_balanced_same_different_retry_after_excluding_80_examples(verified):
    _, _, rows = verified
    before = balanced_select(rows["dev"]["same_different"], 80, 42, "same_different")
    after = balanced_select(
        rows["dev"]["same_different"], 80, 42, "same_different",
        excluded_ids=frozenset(row["id"] for row in before))
    assert not ({row["id"] for row in before} & {row["id"] for row in after})
    assert Counter(row["answer"] for row in after) == {
        "SAME": 40, "DIFFERENT": 40,
    }



def test_casefold_collision_is_excluded_instead_of_weakening_leakage(verified):
    """The exact records that blocked the third attempt differ only by case."""
    _, _, source = verified
    train = next(r for r in source["train"]["same_different"]
                 if r["id"] == "SD-train-00991")
    dev = next(r for r in source["dev"]["same_different"]
               if r["id"] == "SD-dev-00189")
    assert train["prompt"] == "b compared with U"
    assert dev["prompt"] == "B compared with u"
    assert problem_signature(train["prompt"]) == problem_signature(dev["prompt"])
    with pytest.raises(ValueError, match="unique unreserved"):
        balanced_select([dev], 1, 42, "same_different",
                        excluded_signatures=frozenset(
                            {problem_signature(train["prompt"])}))
    assert train["answer"] == dev["answer"] == "DIFFERENT"


def test_third_attempt_uses_disjoint_normalized_questions_and_preserves_length_test(verified):
    """Reproduce the failed 120/80 retry while reserving all prior DEV signatures."""
    _, _, source = verified
    train_source = source["train"]["same_different"]
    dev_source = source["dev"]["same_different"]
    length_signatures = {
        problem_signature(record["prompt"])
        for stage_rows in source["test_length"].values()
        for record in stage_rows
    }
    # Reconstruct the original deterministic ID-only DEV reservations.
    first_dev = balanced_select(dev_source, 80, 42, "same_different")
    second_dev = balanced_select(dev_source, 80, 42, "same_different",
                                 excluded_ids=frozenset(r["id"] for r in first_dev))
    used_dev_ids = frozenset(r["id"] for r in first_dev + second_dev)
    used_dev_signatures = {
        problem_signature(r["prompt"]) for r in first_dev + second_dev
    }
    train = balanced_select(train_source, 120, 42, "same_different",
                            excluded_signatures=frozenset(length_signatures | used_dev_signatures))
    train_signatures = {problem_signature(r["prompt"]) for r in train}
    dev = balanced_select(
        dev_source, 80, 42, "same_different",
        excluded_ids=used_dev_ids,
        excluded_signatures=frozenset(
            length_signatures | used_dev_signatures | train_signatures),
    )
    dev_signatures = {problem_signature(r["prompt"]) for r in dev}
    assert len(train_signatures) == 120
    assert len(dev_signatures) == 80
    assert not train_signatures & dev_signatures
    assert not dev_signatures & used_dev_signatures
    assert not train_signatures & used_dev_signatures
    assert not length_signatures & (train_signatures | dev_signatures)
    assert Counter(r["answer"] for r in train) == {
        "DIFFERENT": 60, "SAME": 60,
    }
    assert Counter(r["answer"] for r in dev) == {
        "DIFFERENT": 40, "SAME": 40,
    }
    assert all(r["level"] in (1, 2, 3) for r in train + dev)
    # The native guard still validates the final converted lesson without
    # any change to its strict cross-partition comparison.
    plan = Plan(steps=2, train_cases=30, width=32, layers=1)
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as directory:
        path = build_stage(
            Path(directory) / "same_different",
            "same_different", None, train=train, dev=dev, plan=plan)
        lesson = Lesson.load(path)
        assert len(lesson.split("train")) == 120
        assert len(lesson.split("examination")) == 24



def test_full_third_attempt_preparation_excludes_prior_exams_and_stays_read_only(
    tmp_path, verified
):
    """Regression for failed preview-003 with two separately consumed DEV sets."""
    _, _, data = verified
    plan = Plan(steps=2, train_cases=30, width=32, layers=1)
    old_runs = []
    for index in (1, 2):
        old_dir = tmp_path / f"previous-{index}"
        prepare(
            old_dir, plan, source=None, prepare_only=True,
            train_per_stage=30 if index == 1 else 120,
            dev_per_stage=80, exclude_dev_from=tuple(old_runs),
        )
        # Only Same/Different was attempted, so other lessons retain
        # their two scarce level-1 quantity DEV examples.
        attempted = old_dir / "runs" / "same_different"
        attempted.mkdir(parents=True)
        (attempted / "contract.json").write_text("{}", encoding="utf-8")
        old_runs.append(old_dir)

    out = tmp_path / "fixed-third-preparation"
    result = prepare(
        out, plan, source=None, prepare_only=True,
        train_per_stage=120, dev_per_stage=80, exclude_dev_from=tuple(old_runs),
    )
    assert result["normalized_signature_isolation"] is True
    assert result["excluded_dev_counts"]["same_different"] == 160
    assert result["excluded_dev_counts"]["quantity"] == 0
    assert not list(out.rglob("*.pt"))
    assert not (out / "lineage").exists()

    protected = {
        problem_signature(record["prompt"])
        for records in data["test_length"].values() for record in records
    }
    old_dev = set()
    for old in old_runs:
        lesson = Lesson.load(old / "lessons" / "same_different" / "manifest.json")
        old_dev.update(
            problem_signature(e.problem)
            for part in ("diagnostic", "validation", "transfer", "examination")
            for e in lesson.split(part)
        )

    all_selected = []
    for stage in STAGES:
        lesson = Lesson.load(out / "lessons" / stage / "manifest.json")
        all_selected.extend(lesson.exercises)
        assert len(lesson.split("train")) == 120
        assert len(lesson.split("examination")) == 24
        if stage == "same_different":
            selected = {problem_signature(e.problem) for e in lesson.exercises}
            assert not selected & old_dev
            assert Counter(e.answer for e in lesson.split("train")) == {
                "DIFFERENT": 60, "SAME": 60,
            }
        if stage == "quantity":
            for part in ("transfer", "examination"):
                assert sum(e.family == "level-1" for e in lesson.split(part)) == 1
    check_leakage(all_selected)
    signatures = [problem_signature(e.problem) for e in all_selected]
    assert len(signatures) == len(set(signatures))
    assert not protected & set(signatures)
