"""Start a NEW native Mentra V2 student, teach discovery strategies, and measure transfer.

Examples (from the repository root):
    python scripts/start_fresh_strategy_student.py --prepare-only --out runs/strategy-data
    python scripts/start_fresh_strategy_student.py --out runs/strategy-fresh-1 --device cpu
    python scripts/start_fresh_strategy_student.py --resume --out runs/strategy-fresh-1

This is independently initialized, engineering-only neural research. It NEVER
modifies previously accepted checkpoints or claims official curriculum mastery.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import atomic_json, save
from mentra.curriculum.coaching import guidance
from mentra.data.lessons import Lesson, PARTITIONS
from mentra.orchestration.runner import run_lesson
from mentra.tokenization.bpe import ByteBPE
from mentra.training.exercises import supervised
from mentra.training.language import LanguageOptions
from mentra.training.session import Session

SOURCE = {
    "source": "Mentra original, programmatically verified strategy teaching examples",
    "license": "CC0-1.0", "verified": True, "authorized": True,
}
PHASES = (
    ("notice", "Read every term."),
    ("compare", "Compare neighboring gaps and ratios."),
    ("hypothesize", "Propose a repeated rule."),
    ("verify", "Check the rule across all transitions."),
    ("apply", "Use a verified rule on the next term."),
)
SPLIT_COUNTS = {"diagnostic": 4, "validation": 6, "transfer": 6, "examination": 6}
TARGETS = ("solution", "strategy")


@dataclass(frozen=True)
class Plan:
    seed: int = 42
    steps: int = 300
    train_cases: int = 12
    batch_size: int = 4
    width: int = 64
    layers: int = 2
    learning_rate: float = 0.001
    max_seconds: float = 3600.0
    device: str = "cpu"

    def validate(self) -> None:
        if not 0 <= self.seed < 2**63 or not 1 <= self.steps <= 100000:
            raise ValueError("seed or steps outside supported range")
        if not 2 <= self.train_cases <= 30 or not 2 <= self.batch_size <= 32:
            raise ValueError("train_cases must be 2..30 and batch_size 2..32")
        if self.width not in {32, 64, 96, 128} or self.layers not in {1, 2, 3, 4}:
            raise ValueError("unsupported bounded research model shape")
        if not 0 < self.learning_rate <= 0.01 or not 0 < self.max_seconds <= 86400:
            raise ValueError("invalid learning rate or runtime budget")
        if self.device not in {"cpu", "cuda", "auto"}:
            raise ValueError("invalid device")


def pattern(family: str, split_index: int, index: int) -> tuple[list[int], int, str, int]:
    """Generate disjoint series across partitions without leaking answer keys."""
    start = 2 + (index * 13) % 31 + split_index * 37
    if family == "add":
        amount = 2 + index % 7
        return [start + amount * n for n in range(4)], start + amount * 4, "differences", amount
    factor = 2 + index % 3
    return [start * factor**n for n in range(4)], start * factor**4, "ratios", factor


def exercise(family: str, partition: str, split_index: int, index: int,
             task: str) -> dict:
    terms, next_value, method, amount = pattern(family, split_index, index)
    values = ", ".join(str(v) for v in terms)
    if task == "solution":
        problem, answer, evaluator = f"Sequence: {values}. Next number?", str(next_value), "numeric"
    elif task == "select":
        problem = f"Sequence: {values}. Which stays constant, differences or ratios?"
        answer, evaluator = method, "casefold"
    elif task == "measure":
        operation = "difference" if family == "add" else "ratio"
        problem = f"Sequence: {values}. First-to-second {operation}?"
        answer, evaluator = str(amount), "numeric"
    else:
        raise ValueError("unrecognized strategy practice task")
    target = "solution" if task == "solution" else "strategy"
    group = f"fresh/{partition}/{family}/{task}"
    return {
        "id": f"{group}/{index}", "skill": "strategy-foundations", "problem": problem,
        "answer": answer, "evaluator": evaluator,
        "explanation": "Compare neighboring changes and test one rule.",
        "hints": [
            {"level": 1, "text": "Read all terms."},
            {"level": 2, "text": "Compare neighbors."},
            {"level": 3, "text": "Test the rule."},
        ],
        "worked_steps": [
            f"Inspect {terms[0]} and {terms[1]}.",
            "Test the same relationship between all neighboring values.",
            "Then apply the method to the question.",
        ],
        "illustration": values, "difficulty": 1.0, "family": f"{family}-{task}",
        "template": group, "generation_group": group, "source_group": group,
        "language": "en", "subject": "mathematics",
        "concepts": ["pattern-discovery", "comparison", "verification"],
        "provenance": SOURCE,
        "strategy": {"id": "compare-test-predict", "target": target,
                     "steps": [{"phase": phase, "text": text} for phase, text in PHASES],
                     "review_phase": "compare" if target == "strategy" else "verify"},
    }


def build_lesson(root: Path, plan: Plan) -> Path:
    """Create verified train-only supervision and disjoint public development splits."""
    plan.validate()
    root.mkdir(parents=True, exist_ok=False)
    seen = set()
    counts = {}
    for split_index, partition in enumerate(PARTITIONS):
        count = plan.train_cases if partition == "train" else SPLIT_COUNTS[partition]
        rows = []
        for family in ("add", "multiply"):
            for index in range(count):
                for task in ("solution", "select", "measure"):
                    row = exercise(family, partition, split_index, index, task)
                    if row["problem"] in seen:
                        raise ValueError("duplicate cross-partition question")
                    seen.add(row["problem"])
                    rows.append(row)
        counts[partition] = len(rows)
        (root / f"{partition}.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows),
            encoding="utf-8",
        )
    manifest = {
        "schema": "mentra-exercise-lesson-v1",
        "id": "engineering/fresh-strategy-foundations", "version": 1,
        "title": "Strategy foundations: observe, compare, test, predict",
        "stage": "strategy-foundations", "grade": "engineering", "subject": "mathematics",
        "language": "en", "skill": "strategy-foundations",
        "objectives": ["Predict unfamiliar number patterns",
                       "Choose an appropriate comparison method",
                       "Compute an intermediate comparison"],
        "prerequisites": [], "concept": "Discover relationships from evidence.",
        "modality": "text", "input_format": "original numeric sequences",
        "answer_format": "numbers or comparison method",
        "data": {partition: f"{partition}.jsonl" for partition in PARTITIONS},
        "training": {
            "steps": plan.steps, "batch_size": plan.batch_size, "gradient_accumulation": 1,
            "learning_rate": plan.learning_rate, "clip_norm": 1.0,
            "optimizer_policy": "reset", "max_seconds": plan.max_seconds,
        },
        "hint_policy": {"max_level": 3, "attempts_per_level": 1, "max_attempts": 4,
                        "diagnostic_feedback": False},
        "replay": {"fraction": 0.15},
        "evaluation": {"max_new_tokens": 16},
        "graduation": {"transfer": 0.0, "examination": 0.0, "retention": 0.0,
                       "max_retention_drop": 1.0, "per_family": {}},
        "strategy_learning": {
            "id": "compare-test-predict", "required_targets": list(TARGETS),
            "minimum_transfer": 0.75, "minimum_examination": 0.75,
        },
        "provenance": SOURCE, "engineering_only": True,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    lesson = Lesson.load(path)
    if len(lesson.exercises) != sum(counts.values()):
        raise RuntimeError("split construction count mismatch")
    return path


def model_config(plan: Plan) -> dict:
    return {
        "profile": "experiment", "vocab_size": 260, "context_size": 512,
        "n_layers": plan.layers, "d_model": plan.width,
        "n_heads": 4 if plan.width % 8 == 0 else 2,
        "intermediate": plan.width * 3,
    }


def make_initial_checkpoint(lesson: Lesson, plan: Plan, output: Path) -> Path:
    """Snapshot a real random Step 0 student with a tokenizer sourced only from TRAIN."""
    tokenizer = ByteBPE((), tuple((e.id, e.fingerprint) for e in lesson.split("train")))
    cfg = model_config(plan)
    options = LanguageOptions(
        experiment=True, model=cfg, seed=plan.seed, device=plan.device,
        total_steps=plan.steps, sequence_length=cfg["context_size"],
        batch_size=plan.batch_size, learning_rate=plan.learning_rate,
        max_runtime_seconds=plan.max_seconds,
        stages=(lesson.manifest["stage"],), lesson_id=lesson.manifest["id"],
    )
    # Never silently truncate a worked explanation or a prediction label.
    for item in lesson.split("train"):
        supervised(item, tokenizer, cfg["context_size"], assistance=guidance(item, 3))
    session = Session(options, tokenizer)
    return save(session.snapshot(step=0, history=[], sources={"root": lesson.sha256}),
                output / "initialization")


def learning_summary(report: dict, out: Path, *, initial: Path) -> dict:
    history = report["training"]["loss_history"] if report["training"]["complete"] else []
    def example(split: str, target: str) -> dict:
        rows = report["assessments"][split]["raw"]
        row = next(r for r in rows if r["learning_target"] == target)
        output = row["response"]
        return {
            "id": row["id"], "prediction": output["continuation"],
            "terminated": output["terminated"], "correct": row["correct"],
        }
    return {
        "status": "experimental neural training complete; not official graduation",
        "fresh_initialization": str(initial),
        "initial_checkpoint_sha256": file_sha256(initial),
        "parent_checkpoint": report["parent"]["path"],
        "model": model_config(Plan(**json.loads((out / "launch.json").read_text())["plan"])),
        "optimizer_updates": report["training"]["costs"]["updates"],
        "answer_tokens_by_target": report["training"]["costs"]["new_labels_by_target"],
        "training_loss_first": history[0]["loss"] if history else None,
        "training_loss_last": history[-1]["loss"] if history else None,
        "decision": report["decision"]["status"],
        "reasons": report["decision"]["reasons"],
        "train": report["assessments"]["train"]["by_learning_target"],
        "transfer": report["assessments"]["transfer"]["by_learning_target"],
        "examination": report["assessments"]["examination"]["by_learning_target"],
        "sample_predictions": {
            split: {target: example(split, target) for target in TARGETS}
            for split in ("train", "transfer")
        },
        "candidate_checkpoint": report["candidate"]["path"],
        "report": str(out / "candidate" / "report.json"),
        "disclaimer": "Engineering-only synthetic data and public tests; does not prove reasoning or strategy mastery.",
    }


def monitor_progress(output: Path, stop: threading.Event, total: int) -> None:
    """Print immutable snapshot progress without modifying the training engine."""
    cursor = output / "candidate" / "training" / "progress.json"
    observed = -1
    while not stop.wait(0.35):
        if not cursor.exists():
            continue
        try:
            pointer = json.loads(cursor.read_text(encoding="utf-8"))
            match = re.search(r"step-(\d+)\.pt", pointer["checkpoint"])
            step = int(match[1]) if match else -1
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if step > observed and (step == 1 or step == total or step % max(1, total // 10) == 0):
            print(f"Checkpoint committed: optimizer step {step}/{total}", flush=True)
        observed = max(observed, step)


def execute(out: Path, plan: Plan, *, prepare_only: bool, resume: bool,
            stop_after: int | None) -> dict:
    out = out.resolve()
    launch = out / "launch.json"
    if resume:
        if not launch.exists():
            raise ValueError("cannot resume: original launch.json not found")
        existing = json.loads(launch.read_text(encoding="utf-8"))
        if existing.get("prepare_only"):
            raise ValueError("a preparation-only directory cannot be resumed as a training lineage")
        plan = Plan(**existing["plan"])
        plan.validate()
        manifest = Path(existing["manifest"])
        initial = Path(existing["initial"])
        if not manifest.is_file() or not initial.is_file():
            raise ValueError("original lesson or root checkpoint missing")
        if file_sha256(initial) != existing["initial_sha256"]:
            raise ValueError("original Step 0 checkpoint changed")
        if prepare_only:
            raise ValueError("--prepare-only cannot be combined with --resume")
    else:
        if out.exists():
            raise ValueError(f"fresh run output already exists: {out}")
        plan.validate()
        # Validate arguments and create no student if preparation is requested.
        out.mkdir(parents=True)
        manifest = build_lesson(out / "lesson", plan)
        lesson = Lesson.load(manifest)
        initial = None if prepare_only else make_initial_checkpoint(lesson, plan, out)
        atomic_json({
            "plan": vars(plan), "manifest": str(manifest),
            "initial": str(initial) if initial else None,
            "initial_sha256": file_sha256(initial) if initial else None,
            "prepare_only": prepare_only,
        }, launch)
    lesson = Lesson.load(manifest)
    if prepare_only:
        return {
            "status": "lesson preparation only; student not initialized",
            "lesson": str(manifest),
            "train_count": len(lesson.split("train")),
            "transfer_count": len(lesson.split("transfer")),
            "examination_count": len(lesson.split("examination")),
            "targets": list(TARGETS), "training_steps_planned": plan.steps,
        }
    print(f"Fresh Step 0 checkpoint: {initial}", flush=True)
    print(f"Model: {model_config(plan)}", flush=True)
    print(f"Training: {plan.steps} updates; train exercises: {len(lesson.split('train'))}; "
          f"device: {plan.device}; starting checkpoint SHA256: {file_sha256(initial)}", flush=True)
    print("Attempt-first assessment, neural updates, and independent evaluation follow.", flush=True)
    stop = threading.Event()
    watcher = threading.Thread(target=monitor_progress, args=(out, stop, plan.steps), daemon=True)
    watcher.start()
    try:
        report = run_lesson(
            manifest, out / "candidate", out / "lineage" / "ledger.json",
            checkpoint=initial, checkpoint_sha256=file_sha256(initial),
            experiment=True, seed=plan.seed, device=plan.device,
            resume=resume, stop_after=stop_after,
        )
    finally:
        stop.set()
        watcher.join(timeout=1.0)
    if report.get("status") == "interrupted_for_recovery":
        return {
            "status": "interrupted safely at immutable checkpoint; original schedule retained",
            "resume_command": f"python scripts/start_fresh_strategy_student.py --resume --out \"{out}\"",
            "checkpoint": report["training"]["checkpoint"],
            "updates_completed": report["training"]["costs"]["updates"],
        }
    result = learning_summary(report, out, initial=initial)
    atomic_json(result, out / "fresh-summary.json")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--train-cases", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--max-seconds", type=float, default=3600.0)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, default=None)
    args = parser.parse_args()
    if args.resume and not args.out:
        parser.error("--resume requires --out")
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps and not args.resume:
        parser.error("--stop-after must lie within the declared --steps")
    if args.resume:
        changed = [name for name, default in (
            ("steps", 300), ("train_cases", 12), ("batch_size", 4),
            ("width", 64), ("layers", 2), ("seed", 42),
            ("learning_rate", 0.001), ("max_seconds", 3600.0),
            ("device", "cpu"),
        ) if getattr(args, name) != default]
        if changed:
            parser.error("--resume uses the original immutable plan; do not pass modified training settings")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = args.out or Path("runs") / f"mentra-fresh-strategy-{stamp}"
    plan = Plan(seed=args.seed, steps=args.steps, train_cases=args.train_cases,
                batch_size=args.batch_size, width=args.width, layers=args.layers,
                learning_rate=args.learning_rate, max_seconds=args.max_seconds, device=args.device)
    try:
        result = execute(out, plan, prepare_only=args.prepare_only, resume=args.resume,
                         stop_after=args.stop_after)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(2, f"Fresh strategy run stopped safely: {error}\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
