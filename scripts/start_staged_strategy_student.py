"""Teach a genuinely fresh Mentra V2 student in verified prerequisite stages.

Do not confuse training-loss decrease, familiar examples or a constant label with
transfer of a discovered rule. All gates are predefined; failed stages stop and
preserve the previous safe checkpoint. Original synthetic fixtures are engineering
only, not official curriculum qualifications or sealed third-party examinations.

Usage:
    python scripts/start_staged_strategy_student.py --out runs/staged-001 --steps-per-stage 300
    python scripts/start_staged_strategy_student.py --resume --out runs/staged-001
    python scripts/start_staged_strategy_student.py --prepare-only --out runs/staged-preview
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
from math import gcd
from pathlib import Path

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import atomic_json, load
from mentra.curriculum.coaching import guidance
from mentra.curriculum.progression import accepted_lessons, read_ledger, write_ledger
from mentra.data.lessons import Lesson, PARTITIONS, check_leakage
from mentra.modeling.language import LanguageConfig
from mentra.orchestration.runner import run_lesson
from mentra.tokenization.bpe import ByteBPE
from mentra.training.exercises import supervised

if __package__:
    from .start_fresh_strategy_student import Plan, make_initial_checkpoint, model_config
else:
    from start_fresh_strategy_student import Plan, make_initial_checkpoint, model_config

STAGES = ("copy", "difference", "ratio", "selection", "application")
FOUNDATION_STAGES = (
    "copy", "quantity", "order", "successor", "difference", "ratio", "selection", "application"
)
RELATIONSHIP_STAGES = FOUNDATION_STAGES[1:]
EXTENSION_STAGES = ("quantity-four", "quantity-five", "quantity-six")
CONSOLIDATION_STAGES = ("quantity-five-consolidated", "quantity-six-consolidated")
STRATIFIED_STAGES = ("quantity-five-stratified", "quantity-six-stratified")
PROGRESSIVE_STAGES = (
    "quantity-small", "quantity-growing", "quantity-plain",
    *RELATIONSHIP_STAGES,
)
PROGRAMS = {
    "original": STAGES,
    "foundation-first": FOUNDATION_STAGES,
    "relationships-first": RELATIONSHIP_STAGES,
    "progressive-quantities": PROGRESSIVE_STAGES,
    "quantity-extension": EXTENSION_STAGES,
    "quantity-consolidation": CONSOLIDATION_STAGES,
    "quantity-stratified": STRATIFIED_STAGES,
}
SPLIT_COUNTS = {"diagnostic": 6, "validation": 8, "transfer": 8, "examination": 8}
# More held-out cases make the 75% per-family gate measurable beyond 2 questions.
FOUNDATION_SPLIT_COUNTS = {
    "diagnostic": 8, "validation": 16, "transfer": 16, "examination": 16,
}
# 6 held-out cases for each 1..5 label, 5 for 1..6, at the same .75 gate.
CONSOLIDATION_SPLIT_COUNTS = {
    "diagnostic": 8, "validation": 30, "transfer": 30, "examination": 30,
}
CONSOLIDATION_OFFSETS = {
    "train": 0, "diagnostic": 30, "validation": 40,
    "transfer": 80, "examination": 120,
}
SOURCE = {
    "source": "Mentra original deterministic, arithmetic-verified engineering teaching",
    "license": "CC0-1.0", "verified": True, "authorized": True,
}
# All plain-counting stages use the same prompt families in every partition.
# The stage descriptions mark a learning objective, never the numeric answer.
PLAIN_QUANTITY_STAGES = {
    "quantity-small": (3, "Small set: "),
    "quantity-four": (4, ""),
    "quantity-five": (5, ""),
    "quantity-six": (6, ""),
    "quantity-five-consolidated": (5, ""),
    "quantity-six-consolidated": (6, ""),
    "quantity-five-stratified": (5, ""),
    "quantity-six-stratified": (6, ""),
    "quantity-growing": (6, "Growing set: "),
    "quantity-plain": (9, "Full set: "),
}
PLAIN_QUANTITY_FRAMES = (
    "How many vertical bars are in {}?",
    "Count the bars in {}. Give the number.",
    "Find the total bars in {}.",
    "Read {}. How many bars?",
    "How many | marks are inside {}?",
    "Count each vertical mark in {}.",
    "Give the bar count for {}.",
    "How many separate | symbols are in {}?",
)
PLAIN_QUANTITY_WRAPPERS = (
    ("[", "]"), ("(", ")"), ("{", "}"), ("<", ">"), ("«", "»"),
)
PLAIN_QUANTITY_OFFSETS = {
    "train": 0, "diagnostic": 30, "validation": 38,
    "transfer": 54, "examination": 70,
}
DISCOVERY = (
    ("notice", "Read the observations."),
    ("compare", "Find neighboring changes."),
    ("hypothesize", "Propose one rule."),
    ("verify", "Check every transition."),
    ("apply", "Use the verified rule."),
)


def numeric_pattern(kind: str, stage: str, split: str, index: int) -> tuple[list[int], int, int]:
    """Independent arithmetic oracle; unique wording and groups protect partitions."""
    if stage in STAGES:
        stage_id = STAGES.index(stage)
    elif stage in FOUNDATION_STAGES:
        stage_id = len(STAGES) + FOUNDATION_STAGES.index(stage)
    elif stage in PROGRESSIVE_STAGES:
        stage_id = len(STAGES) + len(FOUNDATION_STAGES) + PROGRESSIVE_STAGES.index(stage)
    elif stage in EXTENSION_STAGES:
        stage_id = len(STAGES) + len(FOUNDATION_STAGES) + len(PROGRESSIVE_STAGES) + EXTENSION_STAGES.index(stage)
    elif stage in CONSOLIDATION_STAGES:
        stage_id = (len(STAGES) + len(FOUNDATION_STAGES) + len(PROGRESSIVE_STAGES) +
                    len(EXTENSION_STAGES) + CONSOLIDATION_STAGES.index(stage))
    else:
        stage_id = (len(STAGES) + len(FOUNDATION_STAGES) + len(PROGRESSIVE_STAGES) +
                    len(EXTENSION_STAGES) + len(CONSOLIDATION_STAGES) +
                    STRATIFIED_STAGES.index(stage))
    split_id = PARTITIONS.index(split)
    start = 2 + ((index * 7 + split_id * 11 + stage_id * 13) % 43)
    amount = 2 + ((index + split_id) % (4 if kind == "add" else 3))
    if kind == "add":
        terms = [start + i * amount for i in range(4)]
        return terms, start + 4 * amount, amount
    if kind == "multiply":
        terms = [start * amount**i for i in range(4)]
        return terms, start * amount**4, amount
    raise ValueError("unsupported numeric relationship")


@lru_cache(maxsize=1)
def previously_examined_five_prompts() -> frozenset[str]:
    """Exclude the prior public, rejected five-count candidates."""
    protected = set()
    for old_stage, counts in (
        ("quantity-five", FOUNDATION_SPLIT_COUNTS),
        ("quantity-five-consolidated", CONSOLIDATION_SPLIT_COUNTS),
    ):
        for split in PARTITIONS:
            size = 30 if split == "train" else counts[split]
            for index in range(size):
                record = teaching_record(old_stage, split, index, "add", "answer")
                protected.add(record["problem"])
    return frozenset(protected)


def stratified_count_board(stage: str, split: str, index: int) -> tuple[int, list[str]]:
    """Use interleaved positions in all partitions, excluding inspected boards."""
    if stage not in STRATIFIED_STAGES or split not in PARTITIONS:
        raise ValueError("unsupported stratified stage or partition")
    limit = 5 if stage == STRATIFIED_STAGES[0] else 6
    source_index = CONSOLIDATION_OFFSETS[split] + index
    count, rank = 1 + source_index % limit, source_index // limit
    widths = range(13, 19) if limit == 5 else range(19, 22)
    # Quantity-six still contains 1..5-count prompts, so it must exclude
    # all previously inspected five-count questions as well.
    reserved = previously_examined_five_prompts()
    candidates = []
    for width in widths:
        for start in range(width - count + 1):
            cells = ["."] * width
            cells[start:start + count] = ["|"] * count
            prompt = f"Count the bars inside [{' '.join(cells)}]. How many?"
            if prompt not in reserved:
                candidates.append(cells)
    step = next((n for n in (7, 11, 13, 17, 19, 23, 29, 31)
                 if gcd(n, len(candidates)) == 1), None)
    if not step or rank >= len(candidates):
        raise ValueError("insufficient distinct stratified counting layouts")
    board = candidates[((count * 11 + 3) + step * rank) % len(candidates)]
    return count, board


def teaching_record(stage: str, split: str, index: int, kind: str, task: str) -> dict:
    """Verified targets for copy, numeric comparisons, strategy choice and transfer."""
    terms, next_value, amount = numeric_pattern(kind, stage, split, index)
    split_id = PARTITIONS.index(split)
    values = ", ".join(str(n) for n in terms)
    if stage in PLAIN_QUANTITY_STAGES:
        limit, prefix = PLAIN_QUANTITY_STAGES[stage]
        source_index = PLAIN_QUANTITY_OFFSETS[split] + index
        if stage in STRATIFIED_STAGES:
            count, cells = stratified_count_board(stage, split, index)
            marks = "[" + " ".join(cells) + "]"
            problem = f"Count the bars inside {marks}. How many?"
        elif stage in CONSOLIDATION_STAGES:
            source_index = CONSOLIDATION_OFFSETS[split] + index
            # New stage IDs and novel board layouts: no reuse of previously
            # examined quantity-five fixtures. Keep the dot/bar vocabulary and
            # question wording, testing consolidation of the old 1-4 skill.
            count = 1 + source_index % limit
            layout = source_index // limit
            width = (17 if limit == 5 else 21) + layout % 3
            first = layout // 3
            cells = ["."] * width
            for bar in range(count):
                cells[(first + bar) % width] = "|"
            marks = "[" + " ".join(cells) + "]"
            problem = f"Count the bars inside {marks}. How many?"
        elif stage in EXTENSION_STAGES:
            # Keep the accepted Stage 1 board representation, adding one
            # quantity per stage. Wider boards separate new questions from
            # accepted Stage 1 fixtures; unique positions separate splits.
            count = 1 + source_index % limit
            layout = source_index // limit
            # All partitions see the same three board widths; the
            # (width, position) pair is unique for each layout index.
            width = 10 + 4 * (limit - 4) + layout % 3
            first = layout // 3
            cells = ["."] * width
            for bar in range(count):
                cells[(first + bar) % width] = "|"
            marks = "[" + " ".join(cells) + "]"
            problem = f"Count the bars inside {marks}. How many?"
        elif stage == "quantity-small":
            # Space-only layouts become identical under check_leakage's
            # whitespace normalization. Instead represent distinct boards
            # with 6..9 positions, where "." is an empty position and "|"
            # is one item. Wording and vocabulary stay fixed in every split.
            # 6+7+8+9 = 30 unique board layouts for EACH of 1, 2 and 3 bars.
            # Each group of three consecutive source indices contrasts all
            # three quantities on the same board layout. The coprime mapping
            # cycles 30 layouts without repeating a prompt across partitions.
            count = 1 + source_index % 3
            layout = (7 * (source_index // 3)) % 30
            boundaries = (0, 6, 13, 21, 30)
            width = next(
                6 + k for k in range(4)
                if boundaries[k] <= layout < boundaries[k + 1]
            )
            first = layout - boundaries[width - 6]
            cells = ["."] * width
            for bar in range(count):
                cells[(first + bar) % width] = "|"
            marks = "[" + " ".join(cells) + "]"
            problem = f"Count the bars inside {marks}. How many?"
        else:
            stage_index = {"quantity-growing": 1, "quantity-plain": 2}[stage]
            count = 1 + (source_index * 7 + stage_index) % limit
            frame = (source_index * 5 + stage_index) % len(PLAIN_QUANTITY_FRAMES)
            wrapper = (source_index * 3 + stage_index) % len(PLAIN_QUANTITY_WRAPPERS)
            opening, closing = PLAIN_QUANTITY_WRAPPERS[wrapper]
            marks = opening + " ".join("|" for _ in range(count)) + closing
            problem = prefix + PLAIN_QUANTITY_FRAMES[frame].format(marks)
        answer, evaluator = str(count), "numeric"
        explanation = "Each vertical bar counts as one item; count every bar exactly once."
        worked = ("Locate the vertical bar symbols.", "Count each bar once.",
                  "Say the final quantity, not the first or last guess.")
        family = f"count-plain-{count}"
    elif stage == "copy":
        digit = str((7 * index + 3 * PARTITIONS.index(split)) % 10)
        problem = f"Echo the digit [{digit}]. Example {PARTITIONS.index(split)}-{index}."
        answer, evaluator = digit, "exact"
        explanation = "Read the digit in brackets. Repeat only that digit."
        worked = ("Locate the bracketed digit.", "Copy it without changing it.")
        family = "echo"
    elif stage == "quantity":
        # Every partition shares the same distractor vocabulary. Previously
        # punctuation uniquely identified the partition (train always ".",
        # transfer always "-"), confounding measurement of counting transfer.
        # A fixed bijection gives distinct question layouts without a split cue.
        source_index = {"train": 0, "diagnostic": 30, "validation": 38,
                        "transfer": 54, "examination": 70}[split] + index
        layout = (source_index * 997 + 17) % 3600
        count = 1 + layout % 9
        symbols = (".", ":", "~", "-", "+")
        left = symbols[(layout // 9) % 5] * (1 + (layout // 225) % 4)
        right = symbols[(layout // 45) % 5] * (1 + (layout // 900) % 4)
        marks = " ".join("|" for _ in range(count))
        problem = f"Count only the vertical bars in [{left} {marks} {right}]. How many bars?"
        answer, evaluator = str(count), "numeric"
        explanation = "Each vertical bar represents one item. Ignore the other symbols."
        worked = ("Find each | symbol.", "Count the bars one at a time.", "Report the total.")
        family = "count-bars"
    elif stage == "order":
        smaller = 2 + (index * 7 + split_id * 11) % 43
        larger = smaller + 1 + (index + 2 * split_id) % 5
        first, second = (larger, smaller) if index % 2 == 0 else (smaller, larger)
        problem = f"Which number is larger: {first} or {second}?"
        answer, evaluator = str(larger), "numeric"
        explanation = "The greater number represents more than the smaller number."
        worked = (f"Read both numbers: {first} and {second}.",
                  "Compare their values instead of always picking one position.")
        family = "larger-first" if index % 2 == 0 else "larger-second"
    elif stage == "successor":
        offsets = {"train": 0, "diagnostic": 30, "validation": 38,
                   "transfer": 54, "examination": 70}
        number = 1 + index + offsets[split]
        problem = f"What whole number immediately follows {number} when counting by ones?"
        answer, evaluator = str(number + 1), "numeric"
        explanation = "When counting forward by one, the next number is one greater."
        worked = (f"Start at {number}.", "Take one counting step forward.",
                  "Give the new number.")
        family = "next-one"
    elif stage == "difference":
        problem = f"Numbers {terms[0]}, {terms[1]}. What is the increase?"
        answer, evaluator = str(amount), "numeric"
        explanation = "Compare neighbors by subtraction: second minus first."
        worked = (f"Read {terms[0]} and {terms[1]}.", "Subtract the first from the second.")
        family = f"increase-{amount}"
    elif stage == "ratio":
        problem = f"Numbers {terms[0]}, {terms[1]}. What is the multiplier?"
        answer, evaluator = str(amount), "numeric"
        explanation = "Compare neighbors by division: second divided by first."
        worked = (f"Read {terms[0]} and {terms[1]}.", "Divide the second by the first.")
        family = f"multiplier-{amount}"
    elif stage == "selection":
        problem = f"Pattern {values}. Which stays constant: differences or ratios?"
        answer, evaluator = ("differences" if kind == "add" else "ratios"), "casefold"
        explanation = "Compare gaps and multipliers; test what stays constant."
        worked = ("Compare each pair of neighbors.", "Choose the consistent comparison.")
        family = f"choose-{kind}"
    elif stage == "application":
        if task == "solution":
            problem = f"Sequence {values}. What comes next?"
            answer, evaluator = str(next_value), "numeric"
        elif task == "select":
            problem = f"Sequence {values}. Should you check differences or ratios?"
            answer, evaluator = ("differences" if kind == "add" else "ratios"), "casefold"
        elif task == "measure":
            operation = "difference" if kind == "add" else "ratio"
            problem = f"Sequence {values}. First neighbor {operation}?"
            answer, evaluator = str(amount), "numeric"
        else:
            raise ValueError("unexpected application task")
        explanation = "Check which relation persists, then use that relation."
        worked = ("Compare adjacent terms.", "Test all pairs.", "Apply the verified rule.")
        family = f"apply-{kind}-{task}"
    else:
        raise ValueError("unsupported stage")
    group = f"staged/{stage}/{split}/{kind}/{task}"
    foundation_hints = {
        "quantity-small": (
            "Look only at the vertical bars.", "Each | is one item.",
            "Count one, then two, then three as needed.", "Use the worked counting steps."),
        "quantity-four": (
            "Look only at vertical bars.", "One bar means one item.",
            "Count all the bars, including a fourth.", "Use the worked counting steps."),
        "quantity-five": (
            "Look only at vertical bars.", "One bar means one item.",
            "Count all the bars, including a fifth.", "Use the worked counting steps."),
        "quantity-six": (
            "Look only at vertical bars.", "One bar means one item.",
            "Count all the bars, including a sixth.", "Use the worked counting steps."),
        "quantity-five-consolidated": (
            "Count only bars.", "One | is one item.",
            "Count the full set, including five.", "Use worked counting steps."),
        "quantity-six-consolidated": (
            "Count only bars.", "One | is one item.",
            "Count the full set, including six.", "Use worked counting steps."),
        "quantity-five-stratified": (
            "Count only bars.", "Each | is one item.",
            "Count every bar once, including five.", "Use worked counting steps."),
        "quantity-six-stratified": (
            "Count only bars.", "Each | is one item.",
            "Count every bar once, including six.", "Use worked counting steps."),
        "quantity-growing": (
            "Look only at the vertical bars.", "Count each bar exactly once.",
            "Continue counting past three as needed.", "Use the worked counting steps."),
        "quantity-plain": (
            "Look only at the vertical bars.", "Count each bar exactly once.",
            "Continue counting up to nine as needed.", "Use the worked counting steps."),
        "quantity": ("Find the vertical bars.", "Count each bar once.",
                     "Ignore the other symbols.", "Use the worked counting steps."),
        "order": ("Read both values.", "Compare the values, not their positions.",
                  "Find the larger quantity.", "Use the worked comparison steps."),
        "successor": ("Read the starting number.", "Count forward one step.",
                      "Find the number after it.", "Use the worked next-number steps."),
    }
    hints = (
        [{"level": level, "text": hint} for level, hint in
         enumerate(foundation_hints[stage], start=1)]
        if stage in foundation_hints else
        [
            {"level": 1, "text": "Read carefully."},
            {"level": 2, "text": "Compare values."},
            {"level": 3, "text": "Check a rule."},
            {"level": 4, "text": "Follow the worked method."},
        ]
    )
    result = {
        "id": f"{group}/{index}", "skill": f"strategy-{stage}",
        "problem": problem, "answer": answer, "evaluator": evaluator,
        "explanation": explanation,
        "hints": hints,
        "worked_steps": list(worked),
        "illustration": values if stage in STAGES else problem, "difficulty": 1.0,
        "family": family, "template": group, "generation_group": group,
        "source_group": group, "language": "en", "subject": "mathematics",
        "concepts": ["attention", "comparison", "verification"],
        "provenance": SOURCE,
    }
    if stage == "application":
        result["strategy"] = {
            "id": "compare-test-predict",
            "target": "solution" if task == "solution" else "strategy",
            "steps": [{"phase": phase, "text": value} for phase, value in DISCOVERY],
            "review_phase": "verify" if task == "solution" else "compare",
        }
    return result


def build_stage(root: Path, plan: Plan, stage: str, prerequisite: str | None,
                *, split_counts: dict[str, int] | None = None) -> Path:
    """Build immutable, split-disjoint candidate lessons with stage-specific gates."""
    root.mkdir(parents=True, exist_ok=False)
    for partition in PARTITIONS:
        count = plan.train_cases if partition == "train" else (split_counts or SPLIT_COUNTS)[partition]
        rows = []
        for index in range(count):
            kinds = (("add", "multiply") if stage in ("selection", "application") else
                     ("multiply",) if stage == "ratio" else ("add",))
            tasks = ("solution", "select", "measure") if stage == "application" else ("answer",)
            for kind in kinds:
                for task in tasks:
                    rows.append(teaching_record(stage, partition, index, kind, task))
        (root / f"{partition}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
    family_threshold = .75
    manifest = {
        "schema": "mentra-exercise-lesson-v1",
        "id": f"engineering/staged-strategy/{stage}", "version": 1,
        "title": f"Strategy prerequisite: {stage}", "stage": stage, "grade": "engineering",
        "subject": "mathematics", "language": "en", "skill": f"strategy-{stage}",
        "objectives": [f"Learn {stage} before the next strategy prerequisite"],
        "prerequisites": [f"strategy-{prerequisite}"] if prerequisite else [],
        "concept": f"Independent practice and evidence for {stage}",
        "modality": "text", "input_format": "original short teaching prompts",
        "answer_format": "one exact number or name of a comparison",
        "data": {partition: f"{partition}.jsonl" for partition in PARTITIONS},
        "training": {
            "steps": plan.steps, "batch_size": plan.batch_size, "gradient_accumulation": 1,
            "learning_rate": plan.learning_rate, "clip_norm": 1.0, "optimizer_policy": "reset",
            "max_seconds": plan.max_seconds,
        },
        "hint_policy": {
            "max_level": 3 if stage == "application" else 4,
            "attempts_per_level": 1, "max_attempts": 6,
            "diagnostic_feedback": False,
        },
        "replay": {"fraction": .40 if stage in (*CONSOLIDATION_STAGES, *STRATIFIED_STAGES) else .15},
        "evaluation": {"max_new_tokens": 16},
        "graduation": {
            "transfer": family_threshold, "examination": family_threshold,
            "retention": family_threshold, "max_retention_drop": .10,
            "per_family": {},
        },
        "provenance": SOURCE, "engineering_only": True,
    }
    if stage == "application":
        manifest["strategy_learning"] = {
            "id": "compare-test-predict", "required_targets": ["solution", "strategy"],
            "minimum_transfer": .75, "minimum_examination": .75,
        }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    Lesson.load(path)
    return path



def verify_continuation_architecture(saved_config: dict, plan: Plan) -> None:
    """Compare full saved native config with validated requested model shape."""
    expected = asdict(LanguageConfig(**model_config(plan)))
    if saved_config != expected:
        raise ValueError("continuation model architecture differs from accepted checkpoint")


def accepted_quantity_source(source: Path, *, require_four: bool = False) -> tuple[dict, dict]:
    """Verify accepted checkpoint ancestry; rejected candidates never qualify."""
    source = source.resolve()
    path = source / "launch.json"
    if not path.is_file():
        raise ValueError("continuation source launch.json missing")
    launch = json.loads(path.read_text(encoding="utf-8"))
    expected_program = "quantity-extension" if require_four else "progressive-quantities"
    if launch.get("program") != expected_program or launch.get("prepare_only"):
        raise ValueError(f"continuation requires a neural {expected_program} run")
    verify_launch(source, launch)
    ledger = read_ledger(source / "lineage" / "ledger.json")
    if not ledger["engineering_only"] or ledger.get("active"):
        raise ValueError("continuation requires an inactive engineering-only lineage")
    required_skills = {"strategy-quantity-small"}
    if require_four:
        required_skills.add("strategy-quantity-four")
    if set(ledger["competencies"]) != required_skills:
        raise ValueError("source lacks the required accepted quantity competencies")
    head_skill = "strategy-quantity-four" if require_four else "strategy-quantity-small"
    accepted = ledger["competencies"][head_skill]
    if accepted.get("status") != "completed":
        raise ValueError("quantity prerequisite was not accepted")
    evidence = [row for row in ledger["history"]
                if row.get("run_id") == accepted.get("run_id")
                and row.get("skill") == head_skill
                and row.get("status") == "accepted_engineering"]
    if len(evidence) != 1 or ledger["safe_checkpoint"]["sha256"] != evidence[0]["candidate"]["sha256"]:
        raise ValueError("accepted checkpoint differs from lineage evidence")
    head_stage = "quantity-four" if require_four else "quantity-small"
    launch_item = next((item for item in launch["stages"] if item["name"] == head_stage), None)
    if not launch_item:
        raise ValueError("accepted skill is not present in source launch")
    source_manifest = Path(launch_item["manifest"]).resolve()
    if Path(accepted["manifest"]).resolve() != source_manifest:
        raise ValueError("accepted lesson differs from source launch")
    if accepted["dataset_sha256"] != Lesson.load(source_manifest).sha256:
        raise ValueError("accepted lesson data changed")
    accepted_lessons(ledger)
    return launch, ledger


def prepare(out: Path, plan: Plan, *, prepare_only: bool, program: str = "original",
            continue_from: Path | None = None) -> dict:
    """Create original lessons; inherit accepted weights only for verified continuations."""
    if out.exists():
        raise ValueError(f"output directory already exists: {out}")
    plan.validate()
    if program not in PROGRAMS:
        raise ValueError(f"unrecognized staged training program: {program}")
    if (program in {"quantity-extension", "quantity-consolidation", "quantity-stratified"}) != (continue_from is not None):
        raise ValueError("quantity continuation requires a verified source run")
    source = continue_from.resolve() if continue_from else None
    if source and (out.resolve().is_relative_to(source) or source.is_relative_to(out.resolve())):
        raise ValueError("continuation output must be separate from source run")
    source_ledger = (accepted_quantity_source(
        source, require_four=(program in {"quantity-consolidation", "quantity-stratified"}))[1]
        if source else None)
    if source_ledger:
        parent = source_ledger["safe_checkpoint"]
        snapshot = load(parent["path"], expected_sha256=parent["sha256"])
        verify_continuation_architecture(snapshot["config"], plan)
    out.mkdir(parents=True, exist_ok=False)
    previous = ("quantity-four" if program in {"quantity-consolidation", "quantity-stratified"} else
                "quantity-small" if source else None)
    lessons = []
    for stage in PROGRAMS[program]:
        split_counts = (
            CONSOLIDATION_SPLIT_COUNTS if program in {"quantity-consolidation", "quantity-stratified"} else
            FOUNDATION_SPLIT_COUNTS if program != "original" else SPLIT_COUNTS
        )
        path = build_stage(out / "lessons" / stage, plan, stage, previous,
                           split_counts=split_counts)
        lessons.append((stage, path, Lesson.load(path)))
        previous = stage
    earlier = ([e for prior in accepted_lessons(source_ledger) for e in prior.exercises]
               if source_ledger else [])
    check_leakage(earlier + [
        exercise for _, _, lesson in lessons for exercise in lesson.exercises
    ])
    # Check all guided prompts against the shared 512-token native student context
    # BEFORE opening any checkpoint/ledger or consuming an assessment.
    first = lessons[0][2]
    tokenizer = ByteBPE((), tuple((e.id, e.fingerprint) for e in first.split("train")))
    for _, _, lesson in lessons:
        for example in lesson.split("train"):
            level = lesson.manifest["hint_policy"]["max_level"]
            supervised(example, tokenizer, 512, assistance=guidance(example, level))
    if prepare_only:
        initial = None
    elif source_ledger:
        initial = Path(source_ledger["safe_checkpoint"]["path"])
    else:
        initial = make_initial_checkpoint(first, plan, out)
    if source_ledger and not prepare_only:
        # Clone accepted history into a new ledger, never mutate old run data.
        write_ledger(out / "lineage" / "ledger.json", source_ledger)
    launch = {
        "schema": "mentra-staged-strategy-launch-v1",
        "program": program, "plan": vars(plan), "prepare_only": prepare_only,
        "stages": [{ "name": stage, "manifest": str(path),
                     "hash": lesson.sha256} for stage, path, lesson in lessons],
        "initial": str(initial) if initial else None,
        "initial_sha256": file_sha256(initial) if initial else None,
        "continue_from": str(source) if source else None,
        "source_ledger_digest": source_ledger["digest"] if source_ledger else None,
    }
    atomic_json(launch, out / "launch.json")
    return launch


def verify_launch(out: Path, launch: dict) -> tuple[Plan, Path]:
    """Fail closed on changed plans, learning files and the starting neural weights."""
    if launch.get("schema") != "mentra-staged-strategy-launch-v1":
        raise ValueError("unrecognized staged strategy run")
    if launch.get("prepare_only"):
        raise ValueError("a preparation-only run cannot be resumed as neural training")
    plan = Plan(**launch["plan"])
    plan.validate()
    initial = Path(launch["initial"])
    if not initial.is_file() or file_sha256(initial) != launch["initial_sha256"]:
        raise ValueError("original immutable Step 0 checkpoint is missing or changed")
    program = launch.get("program", "original")
    if program not in PROGRAMS or [s["name"] for s in launch["stages"]] != list(PROGRAMS[program]):
        raise ValueError("stage contract has changed")
    for item in launch["stages"]:
        if Lesson.load(item["manifest"]).sha256 != item["hash"]:
            raise ValueError("immutable curriculum source files changed")
    source = launch.get("continue_from")
    if program in {"quantity-extension", "quantity-consolidation", "quantity-stratified"}:
        if not source or not launch.get("source_ledger_digest"):
            raise ValueError("missing trusted continuation source")
        _, previous = accepted_quantity_source(
            Path(source), require_four=(program in {"quantity-consolidation", "quantity-stratified"}))
        if previous["digest"] != launch["source_ledger_digest"]:
            raise ValueError("source accepted evidence changed after launch")
        if previous["safe_checkpoint"]["sha256"] != launch["initial_sha256"]:
            raise ValueError("source checkpoint changed after launch")
        current = read_ledger(out / "lineage" / "ledger.json")
        for skill, accepted in previous["competencies"].items():
            if current["competencies"].get(skill) != accepted:
                raise ValueError(f"continuation lost accepted prerequisite evidence: {skill}")
    elif source:
        raise ValueError("unexpected source on fresh training program")
    return plan, initial


def report_stage(report: dict) -> dict:
    """Separate each failure mode so a constant reply cannot look like strategy learning."""
    result = report["assessments"]["transfer"]
    predictions = Counter(row["response"]["continuation"] for row in result["raw"])
    history = report["training"]["loss_history"]
    return {
        "stage": report["lesson"]["stage"], "decision": report["decision"]["status"],
        "reasons": report["decision"]["reasons"],
        "updates": report["training"]["costs"]["updates"],
        "loss_first": history[0]["loss"], "loss_last": history[-1]["loss"],
        "transfer_accuracy": result["accuracy"], "family_accuracy": result["by_family"],
        "target_accuracy": result.get("by_learning_target", {}),
        "most_common_responses": predictions.most_common(3),
        "rehearsed_prior_examples": len(report["replay_ids"]),
        "parent_checkpoint": report["parent"]["path"],
        "candidate_checkpoint": report["candidate"]["path"],
    }


def execute(out: Path, plan: Plan, *, prepare_only: bool = False,
            resume: bool = False, program: str = "original",
            continue_from: Path | None = None) -> dict:
    out = out.resolve()
    if resume:
        if not (out / "launch.json").is_file():
            raise ValueError("cannot resume: immutable launch.json not found")
        launch = json.loads((out / "launch.json").read_text(encoding="utf-8"))
    else:
        launch = prepare(out, plan, prepare_only=prepare_only, program=program,
                         continue_from=continue_from)
    if prepare_only:
        return {
            "status": "prepared only; no neural student or checkpoint initialized",
            "stages": [s["name"] for s in launch["stages"]],
            "source": "original engineering teaching examples",
            "path": str(out / "launch.json"),
        }
    plan, initial = verify_launch(out, launch)
    stage_order = PROGRAMS[launch.get("program", "original")]
    print(f"Accepted parent checkpoint: {initial}" if launch.get("continue_from") else
          f"Fresh student Step 0: {initial}", flush=True)
    print(f"Architecture: {model_config(plan)}", flush=True)
    print(f"Stage order: {', '.join(stage_order)}; {plan.steps} updates/stage", flush=True)
    ledger = out / "lineage" / "ledger.json"
    results = []
    status = "complete"
    for index, item in enumerate(launch["stages"]):
        name = item["name"]
        run_dir = out / "runs" / name
        recovery = (run_dir / "contract.json").exists()
        print(f"STAGE {index+1}/{len(stage_order)}: {name}", flush=True)
        report = run_lesson(
            item["manifest"], run_dir, ledger,
            checkpoint=initial if index == 0 else None,
            checkpoint_sha256=launch["initial_sha256"] if index == 0 else None,
            experiment=True, seed=plan.seed, device=plan.device,
            method="attempt-first", resume=recovery,
        )
        if report.get("status") == "interrupted_for_recovery":
            status = "interrupted"
            results.append({"stage": name, "status": "checkpoint_saved",
                            "updates": report["training"]["costs"]["updates"]})
            break
        metric = report_stage(report)
        results.append(metric)
        print(f"  Transfer {metric['transfer_accuracy']:.1%}; "
              f"loss {metric['loss_first']:.3f} -> {metric['loss_last']:.3f}; "
              f"decision {metric['decision']}", flush=True)
        print(f"  Families: {metric['family_accuracy']}; "
              f"frequent predictions: {metric['most_common_responses']}", flush=True)
        if metric["decision"] != "accepted_engineering":
            status = "stopped_on_unmet_prerequisite"
            print("STOP: previous safe checkpoint preserved. No later lesson was trained.", flush=True)
            break
    summary = {
        "status": status, "engineering_only": True,
        "initial_checkpoint": str(initial),
        "initial_sha256": launch["initial_sha256"],
        "continued_from": launch.get("continue_from"),
        "stage_order": list(stage_order), "stages": results,
        "completed_prerequisites": sum(row.get("decision") == "accepted_engineering" for row in results),
        "safe_ledger": str(ledger),
        "limitations": [
            "Synthetic public evaluation is not an independent Academy exam.",
            "Training success requires held-out evidence, not low loss or a popular answer.",
            "New student learns via neural gradient updates; explanatory text alone is not understanding.",
        ],
    }
    atomic_json(summary, out / "stage-summary.json")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--steps-per-stage", type=int, default=300)
    p.add_argument("--train-cases", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--learning-rate", type=float, default=.001)
    p.add_argument("--max-seconds", type=float, default=3600.0)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    p.add_argument("--with-number-foundations", action="store_true",
                   help="add quantity, comparison, and successor prerequisites; old runs stay compatible")
    p.add_argument("--relationships-first", action="store_true",
                   help="start with quantity relationships, omitting copying as a prerequisite")
    p.add_argument("--progressive-quantities", action="store_true",
                   help="teach plain groups of 1-3, then 1-6, then 1-9 before distractors")
    p.add_argument("--continue-quantities-from", type=Path,
                   help="extend the accepted quantity-small checkpoint in a new lineage")
    p.add_argument("--consolidate-quantities-from", type=Path,
                   help="consolidate counting from the accepted quantity-four checkpoint")
    p.add_argument("--stratify-quantities-from", type=Path,
                   help="continue from accepted quantity-four with position-stratified lessons")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.resume and (not a.out or a.prepare_only):
        p.error("--resume requires --out and excludes --prepare-only")
    if a.resume and (
        a.steps_per_stage != 300 or a.train_cases != 12 or a.batch_size != 4 or
        a.width != 64 or a.layers != 2 or a.seed != 42 or a.learning_rate != .001 or
        a.max_seconds != 3600.0 or a.device != "cpu"
    ):
        p.error("resume uses the original frozen run; do not override hyperparameters")
    if sum((a.with_number_foundations, a.relationships_first, a.progressive_quantities,
            a.continue_quantities_from is not None,
            a.consolidate_quantities_from is not None,
            a.stratify_quantities_from is not None)) > 1:
        p.error("choose only one stage-selection flag")
    if a.resume and (a.with_number_foundations or a.relationships_first or
                     a.progressive_quantities or a.continue_quantities_from is not None
                     or a.consolidate_quantities_from is not None
                     or a.stratify_quantities_from is not None):
        p.error("resume follows the frozen launch program; omit stage-selection flags")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = a.out or Path("runs") / f"staged-strategy-{stamp}"
    plan = Plan(seed=a.seed, steps=a.steps_per_stage, train_cases=a.train_cases,
                batch_size=a.batch_size, width=a.width, layers=a.layers,
                learning_rate=a.learning_rate, max_seconds=a.max_seconds, device=a.device)
    try:
        answer = execute(
            out, plan, prepare_only=a.prepare_only, resume=a.resume,
            continue_from=(a.stratify_quantities_from or a.consolidate_quantities_from
                           or a.continue_quantities_from),
            program=(
                "quantity-stratified" if a.stratify_quantities_from is not None else
                "quantity-consolidation" if a.consolidate_quantities_from is not None else
                "quantity-extension" if a.continue_quantities_from is not None else
                "progressive-quantities" if a.progressive_quantities else
                "relationships-first" if a.relationships_first else
                "foundation-first" if a.with_number_foundations else "original"
            ),
        )
    except (ValueError, RuntimeError, OSError) as error:
        p.exit(2, f"Staged strategy student stopped safely: {error}\n")
    print(json.dumps(answer, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
