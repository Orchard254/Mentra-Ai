"""Staged strategy experiment: balanced relationships, gates, clean weights and recovery."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict

import pytest

from mentra.data.lessons import Lesson, PARTITIONS, check_leakage
from mentra.modeling.language import LanguageConfig
from scripts.start_fresh_strategy_student import Plan, model_config
from scripts.start_staged_strategy_student import (
    CONSOLIDATION_SPLIT_COUNTS, CONSOLIDATION_STAGES, STRATIFIED_STAGES, EXTENSION_STAGES, FOUNDATION_SPLIT_COUNTS, FOUNDATION_STAGES, PROGRESSIVE_STAGES, RELATIONSHIP_STAGES, STAGES, build_stage, execute, numeric_pattern, prepare, report_stage,
    teaching_record, previously_examined_five_prompts, stratified_count_board, verify_continuation_architecture, verify_launch,
)


def test_balanced_strategy_choices_not_one_constant_answer():
    for part in PARTITIONS:
        for index in range(8):
            add = teaching_record("selection", part, index, "add", "answer")
            multiply = teaching_record("selection", part, index, "multiply", "answer")
            assert add["answer"] == "differences"
            assert multiply["answer"] == "ratios"
            assert add["problem"] != multiply["problem"]


def test_comparison_and_prediction_arithmetic_matches_oracle():
    for stage in ("difference", "ratio", "application"):
        for partition in PARTITIONS:
            for index in range(3):
                for kind in ("add", "multiply"):
                    terms, next_number, amount = numeric_pattern(kind, stage, partition, index)
                    if kind == "add":
                        assert all(right - left == amount for left, right in zip(terms, terms[1:]))
                    else:
                        assert all(right == left * amount for left, right in zip(terms, terms[1:]))
                    if stage == "application":
                        answers = {task: teaching_record(
                            stage, partition, index, kind, task
                        )["answer"] for task in ("solution", "select", "measure")}
                        assert answers["solution"] == str(next_number)
                        assert answers["select"] == ("differences" if kind == "add" else "ratios")
                        assert answers["measure"] == str(amount)


def test_stage_manifests_in_order_and_no_cross_stage_leakage(tmp_path):
    plan = Plan(steps=2, train_cases=3, batch_size=2, width=32, layers=1)
    launch = prepare(tmp_path / "prepared", plan, prepare_only=True)
    assert [s["name"] for s in launch["stages"]] == list(STAGES)
    lessons = [Lesson.load(s["manifest"]) for s in launch["stages"]]
    assert all(lesson.manifest["engineering_only"] for lesson in lessons)
    assert all(lesson.manifest["graduation"]["transfer"] > 0 for lesson in lessons)
    assert all(lesson.manifest["graduation"]["retention"] > 0 for lesson in lessons)
    for index, lesson in enumerate(lessons):
        prereq = [] if index == 0 else [f"strategy-{STAGES[index-1]}"]
        assert lesson.manifest["prerequisites"] == prereq
    ratio = lessons[STAGES.index("ratio")]
    assert all(e.family.startswith("multiplier-") for e in ratio.split("train"))
    assert all(
        int(e.problem.split("Numbers ")[1].split(", ")[1].split(".")[0]) ==
        int(e.problem.split("Numbers ")[1].split(", ")[0]) * int(e.answer)
        for e in ratio.split("train")
    )
    assert lessons[-1].manifest["strategy_learning"]["required_targets"] == ["solution", "strategy"]
    check_leakage([row for lesson in lessons for row in lesson.exercises])
    assert not list((tmp_path / "prepared").rglob("*.pt"))


def test_foundation_first_prepares_all_prerequisites_without_training(tmp_path):
    plan = Plan(steps=2, train_cases=30, batch_size=2, width=32, layers=1)
    out = tmp_path / "foundation-preview"
    launch = prepare(out, plan, prepare_only=True, program="foundation-first")
    assert launch["program"] == "foundation-first"
    assert [stage["name"] for stage in launch["stages"]] == list(FOUNDATION_STAGES)
    lessons = [Lesson.load(stage["manifest"]) for stage in launch["stages"]]
    for index, lesson in enumerate(lessons):
        expected = [] if index == 0 else [f"strategy-{FOUNDATION_STAGES[index-1]}"]
        assert lesson.manifest["prerequisites"] == expected
        assert lesson.manifest["graduation"]["transfer"] == .75
    check_leakage([e for lesson in lessons for e in lesson.exercises])
    difference = lessons[FOUNDATION_STAGES.index("difference")]
    counts = Counter(e.family for e in difference.split("transfer"))
    assert len(difference.split("transfer")) == 16
    assert counts == {f"increase-{n}": 4 for n in range(2, 6)}
    for stage in ("quantity", "order", "successor"):
        lesson = lessons[FOUNDATION_STAGES.index(stage)]
        assert all(e.illustration == e.problem for e in lesson.split("train"))
        assert all(e.hints[0][1] != "Read carefully." for e in lesson.split("train"))
    assert not list(out.rglob("*.pt"))


def test_relationships_first_removes_copy_gate_without_changing_original(tmp_path):
    plan = Plan(steps=2, train_cases=30, batch_size=2, width=32, layers=1)
    launch = prepare(
        tmp_path / "relationships", plan,
        prepare_only=True, program="relationships-first",
    )
    assert launch["program"] == "relationships-first"
    assert [row["name"] for row in launch["stages"]] == list(RELATIONSHIP_STAGES)
    lessons = [Lesson.load(row["manifest"]) for row in launch["stages"]]
    assert len(lessons) == 7
    assert lessons[0].manifest["skill"] == "strategy-quantity"
    assert lessons[0].manifest["prerequisites"] == []
    assert "strategy-copy" not in {
        dependency for lesson in lessons for dependency in lesson.manifest["prerequisites"]
    }
    for i, lesson in enumerate(lessons[1:], 1):
        assert lesson.manifest["prerequisites"] == [f"strategy-{RELATIONSHIP_STAGES[i - 1]}"]
    assert len(lessons[0].split("transfer")) == 16
    assert all(lesson.manifest["graduation"]["transfer"] >= .75 for lesson in lessons)
    check_leakage([record for lesson in lessons for record in lesson.exercises])
    assert not list((tmp_path / "relationships").rglob("*.pt"))



def test_progressive_quantity_preparation_with_distinct_splits_and_gates(tmp_path):
    plan = Plan(steps=2, train_cases=30, batch_size=2, width=32, layers=1)
    out = tmp_path / "progressive"
    launch = prepare(out, plan, prepare_only=True, program="progressive-quantities")
    assert [s["name"] for s in launch["stages"]] == list(PROGRESSIVE_STAGES)
    lessons = [Lesson.load(s["manifest"]) for s in launch["stages"]]
    assert lessons[0].manifest["prerequisites"] == []
    assert "strategy-copy" not in {
        p for lesson in lessons for p in lesson.manifest["prerequisites"]
    }
    for i, lesson in enumerate(lessons[1:], 1):
        assert lesson.manifest["prerequisites"] == [f"strategy-{PROGRESSIVE_STAGES[i-1]}"]
    check_leakage([e for lesson in lessons for e in lesson.exercises])
    for stage, max_count in (("quantity-small", 3), ("quantity-growing", 6),
                             ("quantity-plain", 9)):
        lesson = lessons[PROGRESSIVE_STAGES.index(stage)]
        assert lesson.manifest["graduation"]["transfer"] == .75
        assert len(lesson.split("train")) == 30
        assert len(lesson.split("transfer")) == 16
        for part in PARTITIONS:
            examples = lesson.split(part)
            assert examples
            actual = {int(e.answer) for e in examples}
            assert actual <= set(range(1, max_count + 1))
            if part != "diagnostic":
                assert actual == set(range(1, max_count + 1))
            assert all(e.family == f"count-plain-{e.answer}" for e in examples)
            # A constant prediction cannot pass by exploiting the class majority.
            assert set(e.family for e in examples) == {
                f"count-plain-{n}" for n in actual
            }
            # No irrelevant punctuation placed inside the counted bar group.
            for e in examples:
                start = min((e.problem.find(ch) for ch in "[({<«" if ch in e.problem),
                            default=-1)
                assert start >= 0
                end_char = {"[": "]", "(": ")", "{": "}", "<": ">", "«": "»"}[e.problem[start]]
                end = e.problem.index(end_char, start + 1)
                group = e.problem[start + 1:end]
                if stage == "quantity-small":
                    cells = group.split()
                    assert 6 <= len(cells) <= 9
                    assert set(cells) <= {".", "|"}
                    assert cells.count("|") == int(e.answer)
                else:
                    assert group.replace(" ", "") == "|" * int(e.answer)
    assert not list(out.rglob("*.pt"))


def test_small_quantity_boards_are_distinct_across_partitions():
    """One instruction, count-balanced TRAIN, and genuinely novel bar placements."""
    counts_by_split, boards_by_split = {}, {}
    limits = {
        "train": 30, "diagnostic": 8, "validation": 16,
        "transfer": 16, "examination": 16,
    }
    all_prompts = set()
    for split, limit in limits.items():
        counts = Counter()
        boards = set()
        for index in range(limit):
            example = teaching_record("quantity-small", split, index, "add", "answer")
            prompt = example["problem"]
            assert prompt.startswith("Count the bars inside [")
            assert prompt.endswith("]. How many?")
            assert prompt.count("|") == int(example["answer"])
            assert prompt not in all_prompts
            all_prompts.add(prompt)
            cells = prompt.split("[", 1)[1].split("]", 1)[0].split()
            assert 6 <= len(cells) <= 9
            assert set(cells) <= {".", "|"}
            assert cells.count("|") == int(example["answer"])
            assert example["family"] == f"count-plain-{example['answer']}"
            counts[int(example["answer"])] += 1
            boards.add(tuple(cells))
        counts_by_split[split], boards_by_split[split] = counts, boards
        assert set(counts) == {1, 2, 3}
        assert len(boards) == limit
        if split == "train":
            assert counts == {1: 10, 2: 10, 3: 10}
            assert {len(cells) for cells in boards} == {6, 7, 8, 9}
        if split in {"validation", "transfer", "examination"}:
            assert min(counts.values()) >= 5
    for split in ("diagnostic", "validation", "transfer", "examination"):
        assert not boards_by_split["train"] & boards_by_split[split]


def test_continuation_checkpoint_compares_full_native_config():
    """Native checkpoints include config defaults omitted from model_config."""
    plan = Plan(steps=300, train_cases=30, width=64, layers=2)
    minimal = model_config(plan)
    saved = asdict(LanguageConfig(**minimal))
    assert set(saved) > set(minimal)
    assert saved["dropout"] == 0.0
    assert saved["norm_eps"] == 1e-5
    assert saved["rope_base"] == 10000.0
    assert verify_continuation_architecture(saved, plan) is None
    with pytest.raises(ValueError, match="architecture differs"):
        verify_continuation_architecture(saved, Plan(width=96, layers=2))
    changed = {**saved, "rope_base": 8000.0}
    with pytest.raises(ValueError, match="architecture differs"):
        verify_continuation_architecture(changed, plan)


def test_quantity_extension_stages_have_real_new_layouts_and_gates(tmp_path):
    """Continue 1-4, then 1-5, then 1-6 without old-stage duplicates."""
    plan = Plan(steps=2, train_cases=30, batch_size=2, width=32, layers=1)
    lessons = []
    prev = "quantity-small"
    for limit, stage in enumerate(EXTENSION_STAGES, 4):
        path = build_stage(
            tmp_path / stage, plan, stage, prev,
            split_counts=FOUNDATION_SPLIT_COUNTS,
        )
        lesson = Lesson.load(path)
        assert lesson.manifest["prerequisites"] == [f"strategy-{prev}"]
        assert lesson.manifest["graduation"]["transfer"] == .75
        assert lesson.manifest["graduation"]["examination"] == .75
        assert len(lesson.split("train")) == 30
        assert len(lesson.split("transfer")) == 16
        widths = set()
        widths_by_split = {}
        for split in PARTITIONS:
            split_widths = set()
            rows = lesson.split(split)
            assert {int(e.answer) for e in rows} == set(range(1, limit + 1))
            for e in rows:
                assert e.problem.startswith("Count the bars inside [")
                assert e.problem.endswith("]. How many?")
                board = e.problem.split("[", 1)[1].split("]", 1)[0].split()
                assert set(board) <= {"|", "."}
                assert board.count("|") == int(e.answer)
                assert len(board) >= 10 + 4 * (limit - 4)
                widths.add(len(board))
                split_widths.add(len(board))
                assert e.family == f"count-plain-{e.answer}"
            widths_by_split[split] = split_widths
        assert len(widths) == 3
        for split in ("train", "validation", "transfer", "examination"):
            assert widths_by_split[split] == widths
        lessons.append(lesson)
        prev = stage
    check_leakage([e for lesson in lessons for e in lesson.exercises])


def test_consolidation_preserves_mastery_gates_and_uses_novel_board_evidence(tmp_path):
    """New quantity-five exam may not reuse an inspected rejected exam."""
    plan = Plan(steps=2, train_cases=30, batch_size=2, width=32, layers=1)
    lessons = []
    previous = "quantity-four"
    consumed = {
        e.problem for e in Lesson.load(build_stage(
            tmp_path / "old-five", plan, "quantity-five", "quantity-four",
            split_counts=FOUNDATION_SPLIT_COUNTS,
        )).exercises
    }
    for limit, stage in ((5, CONSOLIDATION_STAGES[0]),
                         (6, CONSOLIDATION_STAGES[1])):
        lesson = Lesson.load(build_stage(
            tmp_path / stage, plan, stage, previous,
            split_counts=CONSOLIDATION_SPLIT_COUNTS,
        ))
        assert lesson.manifest["prerequisites"] == [f"strategy-{previous}"]
        assert lesson.manifest["replay"]["fraction"] == .40
        assert lesson.manifest["graduation"]["transfer"] == .75
        assert lesson.manifest["graduation"]["examination"] == .75
        assert lesson.manifest["graduation"]["retention"] == .75
        assert lesson.manifest["graduation"]["max_retention_drop"] == .10
        for split in PARTITIONS:
            rows = lesson.split(split)
            assert {int(e.answer) for e in rows} == set(range(1, limit + 1))
            if split in ("validation", "transfer", "examination"):
                assert len(rows) == 30
                assert Counter(e.answer for e in rows) == {
                    str(n): 30 // limit for n in range(1, limit + 1)
                }
            widths = set()
            for e in rows:
                board = e.problem.split("[", 1)[1].split("]", 1)[0].split()
                assert set(board) <= {"|", "."}
                assert board.count("|") == int(e.answer)
                assert e.family == f"count-plain-{e.answer}"
                assert e.problem not in consumed
                widths.add(len(board))
            if split in ("train", "validation", "transfer", "examination"):
                assert widths == set(range(17 if limit == 5 else 21,
                                           20 if limit == 5 else 24))
        lessons.append(lesson)
        previous = stage
    check_leakage([e for lesson in lessons for e in lesson.exercises])


def test_stratified_boards_do_not_confuse_position_shift_with_counting(tmp_path):
    """All splits have the same position/width ranges, distinct prompts and counts."""
    plan = Plan(steps=2, train_cases=30, batch_size=2, width=32, layers=1)
    old = previously_examined_five_prompts()
    lessons, previous = [], "quantity-four"
    for stage, limit in zip(STRATIFIED_STAGES, (5, 6)):
        lesson = Lesson.load(build_stage(
            tmp_path / stage, plan, stage, previous,
            split_counts=CONSOLIDATION_SPLIT_COUNTS,
        ))
        assert lesson.manifest["prerequisites"] == [f"strategy-{previous}"]
        assert lesson.manifest["replay"]["fraction"] == .40
        assert lesson.manifest["graduation"]["transfer"] == .75
        assert lesson.manifest["graduation"]["examination"] == .75
        assert lesson.manifest["graduation"]["retention"] == .75
        assert lesson.manifest["graduation"]["max_retention_drop"] == .10
        positions = {}
        for split in PARTITIONS:
            records = lesson.split(split)
            expected = {str(n): 30 // limit for n in range(1, limit + 1)}
            if split in ("train", "validation", "transfer", "examination"):
                assert Counter(e.answer for e in records) == expected
            by_count, widths = {}, set()
            for i, exercise in enumerate(records):
                count, cells = stratified_count_board(stage, split, i)
                assert exercise.answer == str(count)
                assert exercise.problem == (
                    f"Count the bars inside [{' '.join(cells)}]. How many?"
                )
                assert exercise.family == f"count-plain-{count}"
                assert count == cells.count("|")
                assert set(cells) <= {"|", "."}
                assert exercise.problem not in old
                width = len(cells)
                widths.add(width)
                assert width in (range(13, 19) if limit == 5 else range(19, 22))
                by_count.setdefault(count, []).append(cells.index("|"))
            positions[split] = by_count
            if split in ("train", "validation", "transfer", "examination"):
                assert widths == (
                    set(range(13, 19)) if limit == 5 else set(range(19, 22))
                )
        for count in range(1, limit + 1):
            # An unseen count should never be separable merely because bars
            # start farther to the right than EVERY training example.
            lo, hi = min(positions["train"][count]), max(positions["train"][count])
            transfer_lo = min(positions["transfer"][count])
            transfer_hi = max(positions["transfer"][count])
            assert transfer_lo <= hi
            assert transfer_hi >= lo
        lessons.append(lesson)
        previous = stage
    check_leakage([e for lesson in lessons for e in lesson.exercises])


def test_stratified_uses_accepted_four_parent_only(tmp_path):
    plan = Plan(steps=2, train_cases=30, width=32, layers=1)
    out = tmp_path / "stratified"
    with pytest.raises(ValueError, match="requires a verified source"):
        prepare(out, plan, prepare_only=True, program="quantity-stratified")
    assert not out.exists()
    with pytest.raises(ValueError, match="source launch.json missing"):
        prepare(out, plan, prepare_only=True, program="quantity-stratified",
                continue_from=tmp_path / "missing")
    assert not out.exists()


def test_consolidation_requires_accepted_source_and_does_not_create_output(tmp_path):
    plan = Plan(steps=2, train_cases=30, width=32, layers=1)
    out = tmp_path / "candidate"
    with pytest.raises(ValueError, match="requires a verified source"):
        prepare(out, plan, prepare_only=True, program="quantity-consolidation")
    assert not out.exists()
    with pytest.raises(ValueError, match="source launch.json missing"):
        prepare(out, plan, prepare_only=True, program="quantity-consolidation",
                continue_from=tmp_path / "missing")
    assert not out.exists()


def test_quantity_extension_fails_closed_without_accepted_source(tmp_path):
    plan = Plan(steps=2, train_cases=30, batch_size=2, width=32, layers=1)
    out = tmp_path / "extension"
    with pytest.raises(ValueError, match="requires a verified source"):
        prepare(out, plan, prepare_only=True, program="quantity-extension")
    assert not out.exists()
    with pytest.raises(ValueError, match="source launch.json missing"):
        prepare(out, plan, prepare_only=True, program="quantity-extension",
                continue_from=tmp_path / "missing")
    assert not out.exists()
    with pytest.raises(ValueError, match="requires a verified source"):
        prepare(out, plan, prepare_only=True, program="original",
                continue_from=tmp_path / "missing")
    assert not out.exists()


def test_foundational_arithmetic_and_balanced_order():
    for split in PARTITIONS:
        families = []
        for i in range(8):
            count = teaching_record("quantity", split, i, "add", "answer")
            shown = count["problem"].split("[", 1)[1].split("]", 1)[0]
            assert shown.count("|") == int(count["answer"])
            assert count["family"] == "count-bars"
            order = teaching_record("order", split, i, "add", "answer")
            left, right = [int(n.strip(" ?")) for n in
                           order["problem"].split(": ", 1)[1].split(" or ")]
            assert max(left, right) == int(order["answer"])
            families.append(order["family"])
            next_number = teaching_record("successor", split, i, "add", "answer")
            source_number = int(next_number["problem"].split("follows ")[1].split(" when")[0])
            assert int(next_number["answer"]) == source_number + 1
        assert families.count("larger-first") == 4
        assert families.count("larger-second") == 4


def test_quantity_transfer_does_not_change_distractor_vocabulary():
    """Counting transfer must not be a disguised punctuation-domain exam."""
    symbols = {".", ":", "~", "-", "+"}
    observed = {}
    all_prompts = set()
    limits = {
        "train": 30, "diagnostic": 8, "validation": 16,
        "transfer": 16, "examination": 16,
    }
    for split, limit in limits.items():
        left_chars, right_chars, counts = set(), set(), set()
        for index in range(limit):
            example = teaching_record("quantity", split, index, "add", "answer")
            assert example["problem"] not in all_prompts
            all_prompts.add(example["problem"])
            contents = example["problem"].split("[", 1)[1].split("]", 1)[0].split()
            left, right = contents[0], contents[-1]
            assert set(left) <= symbols and len(set(left)) == 1
            assert set(right) <= symbols and len(set(right)) == 1
            assert all(mark == "|" for mark in contents[1:-1])
            assert len(contents) - 2 == int(example["answer"])
            left_chars.add(left[0]); right_chars.add(right[0])
            counts.add(int(example["answer"]))
        observed[split] = (left_chars, right_chars, counts)
    for split in ("train", "validation", "transfer", "examination"):
        assert observed[split][0] == symbols
        assert observed[split][1] == symbols
        assert observed[split][2] == set(range(1, 10))


def test_invalid_program_rejected_without_creating_files(tmp_path):
    out = tmp_path / "invalid"
    with pytest.raises(ValueError, match="unrecognized staged training program"):
        prepare(out, Plan(), prepare_only=True, program="unknown")
    assert not out.exists()


def test_preparation_does_not_train_or_qualify(tmp_path):
    out = tmp_path / "staged"
    result = execute(out, Plan(steps=2, train_cases=2, batch_size=2, width=32, layers=1),
                     prepare_only=True)
    assert result["status"].startswith("prepared only")
    with pytest.raises(ValueError, match="preparation-only"):
        verify_launch(out, json.loads((out / "launch.json").read_text()))
    with pytest.raises(ValueError, match="already exists"):
        prepare(out, Plan(), prepare_only=True)


def test_frozen_manifests_refuse_modification(tmp_path):
    out = tmp_path / "staged"
    launch = prepare(out, Plan(steps=2, train_cases=2, batch_size=2,
                               width=32, layers=1), prepare_only=True)
    launch["prepare_only"] = False
    launch["initial"] = str(out / "nonexistent.pt")
    launch["initial_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Step 0 checkpoint"):
        verify_launch(out, launch)


def test_strategy_metrics_expose_constant_answer_bias():
    report = {
        "lesson": {"stage": "selection"},
        "decision": {"status": "rejected", "reasons": ["selection threshold not met"]},
        "assessments": {"transfer": {
            "accuracy": .5, "by_family": {"choose-add": {"count": 2, "accuracy": 0},
                                         "choose-multiply": {"count": 2, "accuracy": 1}},
            "by_learning_target": {"solution": {"count": 4, "accuracy": .5}},
            "raw": [{"response": {"continuation": "ratios"}} for _ in range(4)],
        }},
        "training": {"loss_history": [{"loss": 3.0}, {"loss": .3}],
                     "costs": {"updates": 5}},
        "replay_ids": [],
        "parent": {"path": "parent"},
        "candidate": {"path": "candidate"},
    }
    metric = report_stage(report)
    assert metric["most_common_responses"] == [("ratios", 4)]
    assert metric["family_accuracy"]["choose-add"]["accuracy"] == 0
    assert metric["decision"] == "rejected"


def test_neural_rejection_halts_subsequent_stages(tmp_path):
    plan = Plan(steps=2, train_cases=2, batch_size=2, width=32, layers=1, max_seconds=240)
    out = tmp_path / "live"
    result = execute(out, plan)
    assert result["engineering_only"]
    assert result["stage_order"] == list(STAGES)
    assert len(result["stages"]) == 1
    assert result["stages"][0]["decision"] == "rejected"
    assert not (out / "runs" / "difference").exists()
    assert (out / "initialization" / "step-00000000.pt").exists()
    assert (out / "runs" / "copy" / "report.json").exists()
    assert result["stages"][0]["parent_checkpoint"] == str(out / "initialization" / "step-00000000.pt")
    recovered = execute(out, Plan(), resume=True)
    assert recovered["status"] == result["status"]
    assert recovered["stages"][0]["candidate_checkpoint"] == result["stages"][0]["candidate_checkpoint"]
