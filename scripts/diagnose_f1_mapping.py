"""Diagnostic two-label F1-01 overfit/transfer test and paired pedagogy comparison.

Run from repo root: python scripts/diagnose_f1_mapping.py --device cpu --steps 400
All outputs and candidate checkpoints are experimental; no acceptance is implied.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from mentra.data.lessons import Lesson
from mentra.orchestration.demonstration import compare
from start_attempt_first_pilot import DATA, build, exercise, read_jsonl, save_jsonl

LABELS = ("R", "S")
PARTITIONS = ("train", "diagnostic", "validation", "transfer", "examination")


def build_tiny_lesson(out: Path, *, seed: int, steps: int) -> Path:
    manifest_path = build(
        out, seed=seed, train_count=2, steps=steps,
        max_seconds=900.0, transfer_threshold=0.75,
    )
    lesson_card = next(x for x in read_jsonl(DATA / "lessons.jsonl") if x["id"] == "F1-01")
    directory = manifest_path.parent
    # A minimal exact-copy mapping challenge. The trainer never sees gold keys
    # during independent student inference. Labels are balanced 50/50.
    for partition in PARTITIONS:
        rows = []
        length = 2 if partition == "train" else 8
        for i in range(length):
            if partition == "train":
                left, right = "A", "B"
            else:
                left = f"{partition[:3]}k{i}X"
                right = f"{partition[:3]}k{i}Y"
            selected = left if i % 2 == 0 else right
            problem = f"Map {left}={LABELS[0]}, {right}={LABELS[1]}. Output for {selected}?"
            rows.append(exercise(
                problem, LABELS[i % 2], identifier=f"tiny/{partition}/{i:03d}",
                partition=partition, lesson=lesson_card, index=i,
            ))
        save_jsonl(directory / f"{partition}.jsonl", rows)
    Lesson.load(manifest_path)
    return manifest_path


def summarize(report: dict) -> dict:
    assessments = report["assessments"]
    def metric(part):
        data = assessments[part]
        samples = []
        for row in data["raw"][:4]:
            response = row["response"]
            samples.append({
                "id": row["id"], "correct": row["correct"],
                "generated": response["continuation"],
                "terminated": response["terminated"],
                "token_ids": response["token_ids"][:20],
            })
        return {
            "accuracy": data["accuracy"], "count": data["count"],
            "terminated_count": sum(x["response"]["terminated"] for x in data["raw"]),
            "samples": samples,
        }
    history = report["training"]["loss_history"]
    return {
        "decision": report["decision"]["status"],
        "rejection_reasons": report["decision"].get("reasons", []),
        "first_attempt": report["teaching"]["coaching"]["first_attempt_accuracy"],
        "train": metric("train"),
        "transfer": metric("transfer"),
        "examination": metric("examination"),
        "updates": report["training"]["costs"]["updates"],
        "new_labels": report["training"]["costs"]["new_labels"],
        "last_losses": [round(x["loss"], 5) for x in history[-5:]],
        "parameter_delta_l2": report["training"]["costs"]["parameter_delta_l2"],
        "candidate": report["candidate"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("runs/f1-mapping-diagnosis"))
    args = p.parse_args()
    if not 1 <= args.steps <= 1000:
        p.error("steps must be 1..1000")
    out = args.out.resolve()
    if out.exists():
        p.error(f"output exists: {out}")
    manifest = build_tiny_lesson(out, seed=args.seed, steps=args.steps)
    report = compare(
        (manifest,), out / "comparison",
        seeds=(args.seed, args.seed + 1),
        device=args.device, experiment=True,
    )
    results = []
    dest = out / "candidate-checkpoints"
    dest.mkdir()
    for arm in report["individual_results"]:
        result = arm["lessons"][0]
        item = summarize(result)
        src = Path(item["candidate"]["path"])
        target = dest / f"{arm['seed']}-{arm['method']}.pt"
        shutil.copy2(src, target)
        item["candidate_copy"] = str(target.relative_to(out))
        results.append({"seed": arm["seed"], "method": arm["method"], **item})
    summary = {
        "schema": "mentra-f1-01-diagnosis-v1",
        "engineering_only": True,
        "official_graduation": False,
        "hypothesis": "Can a tiny native neural student fit two short balanced mappings and transfer to new keys?",
        "control": "identical initial weights and matched supervised label/update budgets for each seed",
        "seeds": [args.seed, args.seed + 1],
        "steps_per_arm": args.steps,
        "results": results,
        "paired_checks": report["paired_checks"],
        "limitations": [
            "Local evaluation items share the mapping task template; not sealed exams.",
            "Two-example overfitting is a sanity check, not evidence of broad generalization.",
            "A method comparison with two seeds is exploratory, not a claim of superiority.",
            "Rejected candidates must not advance the Academy checkpoint lineage.",
        ],
    }
    destfile = out / "diagnosis-summary.json"
    destfile.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({
        "summary": str(destfile),
        "paired_checks": len(summary["paired_checks"]),
        "results": [{
            "seed": r["seed"], "method": r["method"],
            "first_attempt": r["first_attempt"],
            "train_accuracy": r["train"]["accuracy"],
            "train_termination": r["train"]["terminated_count"],
            "transfer_accuracy": r["transfer"]["accuracy"],
            "transfer_termination": r["transfer"]["terminated_count"],
            "last_losses": r["last_losses"],
            "decision": r["decision"],
            "sample_train": r["train"]["samples"][0],
            "sample_transfer": r["transfer"]["samples"][0],
        } for r in results],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
