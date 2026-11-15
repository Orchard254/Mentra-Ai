"""Offline `mentra v2 academy` learning commands; old Academy commands unchanged."""
from __future__ import annotations

import json
from pathlib import Path

from ..artifacts.language import atomic_json, load, tokenizer_from_state
from ..curriculum.progression import curriculum_status, read_ledger
from ..data.inventory import inventory
from ..data.lessons import Lesson
from ..evaluation.exercises import assess
from ..inference.student import Student
from ..orchestration.demonstration import compare, demo
from ..orchestration.runner import options_for, run_lesson
from ..tokenization.bpe import digest


def add_commands(commands) -> None:
    root = commands.add_parser("academy", help="validated offline attempt-first neural lessons")
    sub = root.add_subparsers(dest="academy_operation", required=True)
    validate = sub.add_parser("validate", help="strict schema, authorization and leakage validation")
    validate.add_argument("--manifest", type=Path, required=True, action="append")
    validate.add_argument("--ledger", type=Path)
    inv = sub.add_parser("inventory", help="real lesson coverage, including missing and invalid data")
    inv.add_argument("--root", type=Path, default=Path("data/curricula"))
    inv.add_argument("--out", type=Path)
    demonstration = sub.add_parser("demo", help="tiny native two-lesson CPU pipeline; no mastery claim")
    demonstration.add_argument("--out", type=Path, required=True)
    demonstration.add_argument("--seed", type=int, default=42)
    demonstration.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    run = sub.add_parser("run", help="attempt, teach, update, assess, retain and gate one external lesson")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--ledger", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--checkpoint-sha256")
    run.add_argument("--tokenizer", type=Path)
    run.add_argument("--prior-manifest", type=Path, action="append", default=[],
                     help="imported student's verified prior data for replay/retention, not prerequisite graduation")
    run.add_argument("--experiment", action="store_true", help="authorize isolated new experimental initialization")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    run.add_argument("--resume", action="store_true", help="exact registered lesson recovery, not a new lesson")
    run.add_argument("--stop-after", type=int, help="stop at a step inside the manifest's predeclared budget")
    evaluation = sub.add_parser("evaluate", help="unassisted public assessment; protected exams run once via run")
    evaluation.add_argument("--manifest", type=Path, required=True)
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--checkpoint-sha256", required=True)
    evaluation.add_argument("--split", choices=("diagnostic", "validation", "transfer"), default="validation")
    evaluation.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    evaluation.add_argument("--out", type=Path, required=True)
    comparison = sub.add_parser("compare", help="matched native teaching-method arms, individual seed evidence")
    comparison.add_argument("--manifest", type=Path, required=True, action="append")
    comparison.add_argument("--out", type=Path, required=True)
    comparison.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    comparison.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    comparison.add_argument("--checkpoint", type=Path)
    comparison.add_argument("--checkpoint-sha256")
    comparison.add_argument("--experiment", action="store_true")
    inspection = sub.add_parser("inspect", help="inspect reports, curriculum status or compatible native checkpoint")
    targets = inspection.add_mutually_exclusive_group(required=True)
    targets.add_argument("--report", type=Path)
    targets.add_argument("--ledger", type=Path)
    targets.add_argument("--checkpoint", type=Path)
    inspection.add_argument("--checkpoint-sha256")


def execute(args) -> dict:
    try:
        return _execute(args)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise SystemExit(f"academy: {error}") from error


def _execute(args) -> dict:
    operation = args.academy_operation
    if operation == "validate":
        from ..data.lessons import check_leakage
        lessons = tuple(Lesson.load(p) for p in args.manifest)
        check_leakage([e for lesson in lessons for e in lesson.exercises])
        ledger = read_ledger(args.ledger) if args.ledger else {
            "engineering_only": lessons[0].manifest["engineering_only"], "competencies": {}, "history": []}
        return {"valid": True, "datasets": [lesson.sha256 for lesson in lessons],
                **curriculum_status(lessons, ledger)}
    if operation == "inventory":
        result = inventory(args.root)
        if args.out:
            atomic_json(result, args.out)
        return result
    if operation == "demo":
        return demo(args.out, device=args.device, seed=args.seed)
    if operation == "compare":
        result = compare(tuple(args.manifest), args.out, seeds=tuple(args.seeds), device=args.device,
                         checkpoint=args.checkpoint, checkpoint_sha256=args.checkpoint_sha256,
                         experiment=args.experiment)
        return {"report": str(args.out / "comparison.json"), "paired_checks": result["paired_checks"],
                "conclusion": result["conclusion"]}
    if operation == "run":
        result = run_lesson(args.manifest, args.out, args.ledger, checkpoint=args.checkpoint,
            checkpoint_sha256=args.checkpoint_sha256, tokenizer_path=args.tokenizer,
            prior_manifests=tuple(args.prior_manifest),
            experiment=args.experiment, seed=args.seed, device=args.device, resume=args.resume,
            stop_after=args.stop_after)
        return {"report": str(args.out / "report.json"), "decision": result.get("decision"),
                "status": result.get("status", result.get("engineering_status"))}
    if operation == "inspect":
        if args.report:
            return json.loads(args.report.read_text(encoding="utf-8"))
        if args.ledger:
            return read_ledger(args.ledger)
        if not args.checkpoint_sha256:
            raise ValueError("--checkpoint-sha256 is required for trusted checkpoint inspection")
        state = load(args.checkpoint, expected_sha256=args.checkpoint_sha256)
        return {key: state.get(key) for key in ("config", "step", "global_step", "tokens", "weights_sha256",
                                               "parent", "lesson_id", "tokenizer_sha256", "exercise_costs")}
    lesson = Lesson.load(args.manifest)
    identity = digest({"lesson": lesson.sha256, "checkpoint": args.checkpoint_sha256,
                       "partition": args.split, "device": args.device})
    if args.out.exists():
        cached = json.loads(args.out.read_text(encoding="utf-8"))
        if cached.get("identity") != identity:
            raise ValueError("refusing to replace a different assessment")
        return cached
    state = load(args.checkpoint, expected_sha256=args.checkpoint_sha256)
    student = Student(options_for(lesson, state["config"], seed=42, device=args.device),
                      tokenizer_from_state(state), origin=state)
    result = {"identity": identity, "evaluation": assess(
        student, lesson.split(args.split), limit=lesson.manifest["evaluation"]["max_new_tokens"])}
    atomic_json(result, args.out)
    return result
