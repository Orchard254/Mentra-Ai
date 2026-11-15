"""Start a bounded, isolated F1-01 native neural pilot; never promote Academy weights.

Usage (Windows/Linux from repository root):
    python scripts/start_attempt_first_pilot.py --device cpu

This is an engineering-only training experiment using original project-authored
mapping exercises. It is NOT an authorized PP1-G3 Academy graduation run.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

from mentra.data.lessons import Lesson, PARTITIONS, problem_signature
from mentra.orchestration.runner import run_lesson
from mentra.orchestration.demonstration import compare

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "curricula" / "attempt_first_v1"
SOURCE_BANKS = (
    "train_guided.jsonl",
    "train_independent.jsonl",
    "expansion_foundations_train.jsonl",
)
LOOKUP = re.compile(
    r"^Map ([^=,]+)=([^,]+),\s*([^=,]+)=([^.]+)\.\s*Output for (.+)\?$"
)
PROVENANCE = {
    "source": "Mentra project-original F1-01 mapping exercises, locally rule-verified",
    "license": "Project-authorized experimental use only",
    "verified": True,
    "authorized": True,
}


def oracle(problem: str) -> str:
    match = LOOKUP.fullmatch(problem)
    if not match:
        raise ValueError(f"unsupported F1-01 prompt for this verified pilot: {problem!r}")
    a, av, b, bv, query = (part.strip() for part in match.groups())
    if a == b or query not in {a, b}:
        raise ValueError(f"ambiguous mapping in exercise: {problem!r}")
    return {a: av, b: bv}[query]


def exercise(problem: str, expected: str, *, identifier: str, partition: str,
             lesson: dict, index: int) -> dict:
    if oracle(problem) != expected:
        raise ValueError(f"incorrect verified target: {identifier}")
    base = lesson["teaching"]
    # Native byte-token context is 512. Full Academy explanations and five
    # cumulative hints can exceed it; use faithful, bounded mapping guidance
    # for this first pilot instead of silently truncating neural inputs.
    hints = [
        {"level": 1, "text": "Identify the queried key."},
        {"level": 2, "text": "Match that key to its value."},
        {"level": 3, "text": "Each key has its stated value."},
        {"level": 4, "text": "Study a worked mapping."},
        {"level": 5, "text": "Practice, then retry without help."},
    ]
    answer = expected
    return {
        "id": identifier,
        "skill": "F1-01",
        "problem": problem,
        "answer": answer,
        "evaluator": "exact",
        "explanation": "Return the value associated with the requested key.",
        "hints": hints,
        "worked_steps": [
            "Read the requested key.",
            "Find its stated value.",
            f"Return {answer}.",
        ],
        "illustration": base["text_illustrations"][0]["text"],
        "difficulty": 1.0,
        "family": "input-dependent-mapping",
        "template": f"F1-01/{partition}/template",
        "generation_group": f"F1-01/{partition}/generation/{index}",
        "source_group": f"F1-01/{partition}/source",
        "language": "en",
        "subject": "foundation-symbols",
        "concepts": ["mapping", "conditional-on-input", "generalization"],
        "provenance": PROVENANCE,
    }


def build(root: Path, *, seed: int, train_count: int, steps: int,
          max_seconds: float, transfer_threshold: float) -> Path:
    cards = {
        row["id"]: row
        for row in read_jsonl(DATA / "lessons.jsonl")
    }
    card = cards["F1-01"]
    candidates = []
    for name in SOURCE_BANKS:
        for item in read_jsonl(DATA / name):
            if item["lesson_id"] != "F1-01":
                continue
            if item.get("approved_for_neural_training") is True:
                raise ValueError("unexpected source flag; inspect the release")
            problem = item["student_first_attempt"]["prompt"]
            target = item["teacher_only"]["expected_answer"]
            if oracle(problem) != target:
                raise ValueError(f"incorrect source target: {item['id']}")
            candidates.append((item["id"], problem, target))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    if len(candidates) < train_count:
        raise ValueError(f"only {len(candidates)} verified F1-01 items available")
    chosen = candidates[:train_count]
    if len({problem_signature(p) for _, p, _ in chosen}) != len(chosen):
        raise ValueError("duplicate initial training prompts")

    # All locally generated assessment items have distinct keys, explicit
    # partition-specific source groups, and their answer is never fed to the
    # model during an independent attempt. They are NOT sealed Academy exams.
    rows = {
        "train": [
            exercise(p, target, identifier=ident, partition="train",
                     lesson=card, index=i)
            for i, (ident, p, target) in enumerate(chosen)
        ]
    }
    values = ("near", "far", "red", "blue", "warm", "cold", "left", "right")
    for split in ("diagnostic", "validation", "transfer", "examination"):
        items = []
        for i in range(8):
            first = f"{split[:3]}x{i + 101}"
            second = f"{split[:3]}y{i + 301}"
            value_one, value_two = values[i % 8], values[(i + 3) % 8]
            query = first if i % 2 == 0 else second
            problem = f"Map {first}={value_one}, {second}={value_two}. Output for {query}?"
            expected = value_one if i % 2 == 0 else value_two
            items.append(exercise(
                problem, expected, identifier=f"local/{split}/{i:03d}",
                partition=split, lesson=card, index=i
            ))
        rows[split] = items
    signatures = {}
    for split, examples in rows.items():
        for item in examples:
            signature = problem_signature(item["problem"])
            if signature in signatures:
                raise ValueError(
                    f"cross-partition or within-partition duplicate: {signatures[signature]} / {split}"
                )
            signatures[signature] = split

    root.mkdir(parents=True, exist_ok=False)
    data_dir = root / "lesson"
    data_dir.mkdir()
    for split in PARTITIONS:
        save_jsonl(data_dir / f"{split}.jsonl", rows[split])
    manifest = {
        "schema": "mentra-exercise-lesson-v1",
        "id": "engineering/mentra/F1-01/attempt-first-pilot",
        "version": 1,
        "title": "F1-01: input-dependent mapping, controlled neural pilot",
        "stage": "F1",
        "grade": "engineering-only",
        "subject": "foundation-symbols",
        "language": "en",
        "skill": "F1-01",
        "objectives": [card["objective"]],
        "prerequisites": [],
        "concept": card["teaching"]["rule_or_strategy"],
        "modality": "text",
        "input_format": "Map key=value, key=value. Output for key?",
        "answer_format": "exact mapped value",
        "data": {split: f"{split}.jsonl" for split in PARTITIONS},
        "training": {
            "steps": steps,
            "batch_size": 2,
            "gradient_accumulation": 1,
            "learning_rate": 0.001,
            "clip_norm": 1.0,
            "optimizer_policy": "reset",
            "max_seconds": max_seconds,
        },
        "hint_policy": {
            "max_level": 5,
            "attempts_per_level": 1,
            "max_attempts": 7,
            "diagnostic_feedback": False,
        },
        "replay": {"fraction": 0.15},
        "evaluation": {"max_new_tokens": 16},
        "graduation": {
            "transfer": transfer_threshold,
            "examination": transfer_threshold,
            "retention": 0.0,
            "max_retention_drop": 1.0,
            "per_family": {"input-dependent-mapping": transfer_threshold},
        },
        "provenance": PROVENANCE,
        "engineering_only": True,
    }
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    Lesson.load(manifest_path)  # Fail closed before initializing a model.
    return manifest_path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--train-count", type=int, default=12)
    parser.add_argument("--max-seconds", type=float, default=900.0)
    parser.add_argument("--transfer-threshold", type=float, default=0.75)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", action="store_true",
                        help="also run a paired attempt-first/teach-first comparison on two seeds")
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.train_count <= 30:
        parser.error("steps must be positive; train-count must be in 1..30")
    if not 0 <= args.transfer_threshold <= 1 or args.max_seconds <= 0:
        parser.error("invalid threshold/runtime budget")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = (args.out or (ROOT / "runs" / f"F1-01-pilot-{timestamp}")).resolve()
    if out.exists():
        parser.error(f"output already exists: {out}")

    manifest = build(
        out, seed=args.seed, train_count=args.train_count, steps=args.steps,
        max_seconds=args.max_seconds, transfer_threshold=args.transfer_threshold
    )
    print(f"Validated five isolated pilot partitions: {manifest}", flush=True)
    print("Starting real native V2 neural updates (engineering-only).", flush=True)
    result = run_lesson(
        manifest, out / "attempt-first", out / "lineage" / "ledger.json",
        experiment=True, device=args.device, seed=args.seed,
        method="attempt-first",
    )
    summary = {
        "schema": "mentra-F1-01-pilot-summary-v1",
        "engineering_only": True,
        "official_graduation": False,
        "method": "attempt-first",
        "decision": result["decision"]["status"],
        "reasons": result["decision"].get("reasons", []),
        "first_independent_accuracy": result["teaching"]["coaching"]["first_attempt_accuracy"],
        "transfer_accuracy": result["assessments"]["transfer"]["accuracy"],
        "examination_accuracy": result["assessments"]["examination"]["accuracy"],
        "training_costs": result["training"]["costs"],
        "candidate_checkpoint": result["candidate"],
        "result_file": str(out / "attempt-first" / "report.json"),
        "limitations": [
            "This is a small foundation pilot, not a full curriculum training run.",
            "Locally generated evaluation is not an independently sealed exam.",
            "No mastery or attempt-first superiority is established by one run.",
        ],
    }
    if args.compare:
        comparison = compare(
            (manifest,), out / "comparison", seeds=(args.seed, args.seed + 1),
            device=args.device, experiment=True,
        )
        summary["comparison_file"] = str(out / "comparison" / "comparison.json")
        summary["paired_checks"] = comparison["paired_checks"]
    summary_path = out / "pilot-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str), flush=True)
    print(f"Training reports and checkpoint receipts: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
