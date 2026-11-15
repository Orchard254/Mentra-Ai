"""Preview strategy teaching or run a genuine native V2 experimental pilot.

Preview (no neural training):
    python scripts/demo_strategy_learning.py
Neural training (candidate only, grade mastery NOT implied):
    python scripts/demo_strategy_learning.py --native --out runs/strategy-pilot-1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from mentra.curriculum.coaching import guidance
from mentra.data.lessons import Lesson
from mentra.data.strategy_fixtures import write_strategy_fixtures
from mentra.orchestration.runner import run_lesson


def preview(manifest: Path) -> dict:
    lesson = Lesson.load(manifest)
    sample = next(e for e in lesson.split("train") if e.strategy.target == "solution")
    return {
        "lesson": lesson.manifest["id"],
        "status": "engineering fixture; not learned or KICD-approved",
        "discovery_phases": [phase for phase, _ in sample.strategy.steps],
        "teaching_preview": {
            "problem": sample.problem,
            "teacher_answer": sample.answer,
            "first_attempt_assistance": guidance(sample, 0),
            "after_first_attempt_level_2": guidance(sample, 2),
            "after_first_attempt_level_3": guidance(sample, 3),
        },
        "per_split": {
            split: {target: sum(
                e.strategy.target == target for e in lesson.split(split)
            ) for target in ("solution", "strategy")}
            for split in ("train", "diagnostic", "validation", "transfer", "examination")
        },
        "native_trained": False,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="fresh output root")
    p.add_argument("--native", action="store_true", help="perform real experimental neural updates")
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = p.parse_args()
    if args.native and not args.out:
        p.error("--native requires --out")
    if args.out:
        root = args.out.resolve()
        if root.exists():
            p.error(f"output root exists: {root}; never overwrite a run")
        root.mkdir(parents=True)
        manifest = write_strategy_fixtures(root / "lesson")
        if args.native:
            report = run_lesson(manifest, root / "candidate", root / "lineage" / "ledger.json",
                                experiment=True, seed=42, device=args.device)
            result = {
                "status": "real neural experiment; NOT official graduation",
                "optimizer_updates": report["training"]["costs"]["updates"],
                "learning_target_token_costs": report["training"]["costs"]["new_labels_by_target"],
                "decision": report["decision"]["status"],
                "reasons": report["decision"]["reasons"],
                "transfer": report["assessments"]["transfer"]["by_learning_target"],
                "examination": report["assessments"]["examination"]["by_learning_target"],
                "report": str(root / "candidate" / "report.json"),
            }
        else:
            result = preview(manifest)
    else:
        with TemporaryDirectory(prefix="mentra-strategy-") as tmp:
            manifest = write_strategy_fixtures(Path(tmp) / "lesson")
            result = preview(manifest)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
