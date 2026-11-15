"""Isolated native V2 pilot using original KICD-aligned Grade 1 addition content.

Only an engineering experiment: no official KICD teaching approval or Academy
graduation. Checkpoints remain in a private run output, not accepted weights.
Usage: python scripts/start_kicd_math_pilot.py --device cpu --steps 120
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from mentra.data.lessons import Lesson, PARTITIONS, problem_signature
from mentra.orchestration.runner import run_lesson

ROOT = Path(__file__).resolve().parents[1]
CURRICULA = ROOT / "data" / "curricula"
PACK = CURRICULA / "kicd_aligned_v1"
SKILL = "G1-MATH-ADD"
PROVENANCE = {
    "source": "Mentra original Grade 1 mathematics pilot based on KICD-aligned topics",
    "license": "Original Mentra-authored exercises; no KICD text reproduced",
    "verified": True,
    "authorized": True,
}
PATTERN = re.compile(r"picks (\d+) .+? and (\d+) .+?\. How many pieces altogether\?")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def supervised_record(record: dict, partition: str, index: int) -> dict:
    prompt = record["student_first_attempt"]["prompt"]
    answer = record["teacher_only"]["expected_answer"]
    match = PATTERN.search(prompt)
    if match is None or str(int(match[1]) + int(match[2])) != answer:
        raise ValueError(f"Grade 1 addition answer validation failed: {record['id']}")
    return exercise(record["id"], prompt, answer, partition, index)


def exercise(identifier: str, problem: str, answer: str, partition: str, index: int) -> dict:
    if not answer.isdecimal():
        raise ValueError("Only independently verified nonnegative totals are supported")
    return {
        "id": identifier,
        "skill": SKILL,
        "problem": problem,
        "answer": answer,
        "evaluator": "numeric",
        "explanation": "Count the two groups and combine their totals.",
        "hints": [
            {"level": 1, "text": "Find the two amounts."},
            {"level": 2, "text": "Count both groups together."},
            {"level": 3, "text": "Add the two numbers."},
            {"level": 4, "text": "Study the worked addition."},
            {"level": 5, "text": "Try again without a hint."},
        ],
        "worked_steps": [
            "Find the number in each group.",
            "Add both amounts.",
            f"Here the correct total is {answer}.",
        ],
        "illustration": "2 mangoes plus 3 mangoes makes 5 mangoes.",
        "difficulty": 1.,
        "family": "grade1-single-digit-addition",
        "template": f"grade1-addition/{partition}/text",
        "generation_group": f"grade1-addition/{partition}/{index}",
        "source_group": f"grade1-addition/{partition}/source",
        "language": "en",
        "subject": "Mathematical Activities",
        "concepts": ["counting", "addition", "daily-life-problems"],
        "provenance": PROVENANCE,
    }


def build(out: Path, *, steps: int, max_seconds: float) -> Path:
    pointer = json.loads((CURRICULA / "active_curriculum.json").read_text(encoding="utf-8"))
    if pointer["educational_default"] != "kicd_aligned_v1/manifest.json":
        raise ValueError("Expected KICD-aligned educational data, not synthetic F1 fixtures")
    cards = {x["id"]: x for x in read_jsonl(PACK / "lessons.jsonl")}
    card = cards[SKILL]
    banks = read_jsonl(PACK / "train_guided.jsonl") + read_jsonl(PACK / "train_independent.jsonl")
    pilot_train = [row for row in banks if row["lesson_id"] == SKILL]
    public = [row for row in read_jsonl(PACK / "public_diagnostic.jsonl") if row["lesson_id"] == SKILL]
    if len(pilot_train) != 12 or len(public) != 5:
        raise ValueError("Expected 12 Grade 1 training examples and 5 public diagnostic examples")
    if any(row.get("approved_for_neural_training") for row in pilot_train):
        raise ValueError("Draft release authorization changed unexpectedly")
    parts = {"train": [supervised_record(r, "train", i) for i, r in enumerate(pilot_train)],
             "diagnostic": [supervised_record(r, "diagnostic", i) for i, r in enumerate(public)]}
    for partition in ("validation", "transfer", "examination"):
        rows = []
        for i in range(5):
            first, second = (i * 2 + 1), (i * 3 + 2)
            # Distinct, locally generated items are *not* sealed official exams.
            person = f"Learner-{partition[:3]}-{i+1}"
            prompt = (f"{person} has {first} mangoes and receives {second} guavas. "
                      "How many fruits altogether?")
            rows.append(exercise(f"local/{partition}/{i}", prompt, str(first + second), partition, i))
        parts[partition] = rows
    signatures: dict[str, str] = {}
    for partition, rows in parts.items():
        for row in rows:
            signature = problem_signature(row["problem"])
            if signature in signatures:
                raise ValueError(f"Cross-partition duplicate: {signatures[signature]} and {partition}")
            signatures[signature] = partition
    out.mkdir(parents=True, exist_ok=False)
    lesson_dir = out / "lesson"
    lesson_dir.mkdir()
    for partition in PARTITIONS:
        (lesson_dir / f"{partition}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in parts[partition]),
            encoding="utf-8",
        )
    obj = {
        "schema": "mentra-exercise-lesson-v1",
        "id": "engineering/kicd/G1-MATH-ADD-pilot",
        "version": 1,
        "title": "Grade 1 everyday addition from original KICD-aligned pack",
        "stage": "G1",
        "grade": "G1-engineering-only",
        "subject": "Mathematical Activities",
        "language": "en",
        "skill": SKILL,
        "objectives": [card["objective"]],
        "prerequisites": [],
        "concept": "Add two single-digit amounts using familiar objects.",
        "modality": "text",
        "input_format": "English everyday addition word problem",
        "answer_format": "Nonnegative integer total",
        "data": {split: f"{split}.jsonl" for split in PARTITIONS},
        "training": {
            "steps": steps,
            "batch_size": 2,
            "gradient_accumulation": 1,
            "learning_rate": .001,
            "clip_norm": 1.,
            "optimizer_policy": "reset",
            "max_seconds": max_seconds,
        },
        "hint_policy": {"max_level": 5, "attempts_per_level": 1,
                        "max_attempts": 7, "diagnostic_feedback": False},
        "replay": {"fraction": .15},
        "evaluation": {"max_new_tokens": 8},
        "graduation": {"transfer": .8, "examination": .8,
                       "retention": 0., "max_retention_drop": 1.,
                       "per_family": {"grade1-single-digit-addition": .8}},
        "provenance": PROVENANCE,
        "engineering_only": True,
    }
    path = lesson_dir / "manifest.json"
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Lesson.load(path)
    return path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-seconds", type=float, default=900.)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not 1 <= args.steps <= 400 or args.max_seconds <= 0:
        p.error("steps must be 1..400, max seconds must be positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = (args.out or ROOT / "runs" / f"kicd-g1-addition-{stamp}").resolve()
    if out.exists():
        p.error(f"output already exists: {out}")
    manifest = build(out, steps=args.steps, max_seconds=args.max_seconds)
    report = run_lesson(manifest, out / "attempt-first", out / "lineage" / "ledger.json",
                        experiment=True, seed=args.seed, device=args.device, method="attempt-first")
    summary = {
        "schema": "mentra-kicd-math-pilot-v1",
        "source_pack": "data/curricula/kicd_aligned_v1/",
        "skill": SKILL,
        "engineering_only": True,
        "official_graduation": False,
        "first_attempt": report["teaching"]["coaching"]["first_attempt_accuracy"],
        "training_accuracy": report["assessments"]["train"]["accuracy"],
        "transfer_accuracy": report["assessments"]["transfer"]["accuracy"],
        "examination_accuracy": report["assessments"]["examination"]["accuracy"],
        "optimizer_steps": report["training"]["costs"]["updates"],
        "decision": report["decision"]["status"],
        "reasons": report["decision"].get("reasons", []),
        "candidate": report["candidate"],
        "raw_transfer_samples": [
            {"id": r["id"], "response": r["response"]["continuation"], "correct": r["correct"]}
            for r in report["assessments"]["transfer"]["raw"][:5]
        ],
        "limitations": [
            "This is a draft originally authored lesson inspired by KICD's maths structure, not KICD-approved training.",
            "The local evaluation is public engineering-only material, not a sealed exam.",
            "No grade completion or general intelligence is proved by this pilot.",
        ],
    }
    path = out / "pilot-summary.json"
    path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
