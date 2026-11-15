"""One maintained CLI for native model training, evaluation and inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .. import __version__
from ..artifacts.checkpoints import file_sha256, load_checkpoint, model_from_checkpoint
from ..infrastructure.doctor import run_doctor
from ..inference.generate import generate
from ..training.trainer import AcademyTrainOptions, TrainOptions, train, train_academy_k0
from ..evaluation.metrics import evaluate, evaluate_exercises
from ..tokenization.byte import ByteTokenizer
from ..data.corpus import load_exercises
import torch


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mentra", description="Original native Mentra model development CLI")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check actual in-memory neural training, no external network")
    f = sub.add_parser("foundation-train", help="bounded procedural foundation lessons on CPU")
    f.add_argument("--output-dir", type=Path, required=True)
    f.add_argument("--max-steps", type=int, default=1200)
    repair = sub.add_parser("foundation-repair", help="bounded comparison repair from copying weights")
    repair.add_argument("--parent", type=Path, required=True)
    repair.add_argument("--output-dir", type=Path, required=True)
    repair.add_argument("--max-steps", type=int, default=1200)
    scaffold = sub.add_parser("foundation-scaffold", help="public diagnostic scaffold teaching")
    scaffold.add_argument("--parent", type=Path, required=True)
    scaffold.add_argument("--data-dir", type=Path, required=True)
    scaffold.add_argument("--audit", type=Path, required=True)
    scaffold.add_argument("--output-dir", type=Path, required=True)
    scaffold.add_argument("--max-steps", type=int, default=1000)
    t = sub.add_parser("train", help="train original student weights from scratch or resume")
    t.add_argument("--train-file", type=Path, required=True)
    t.add_argument("--val-file", type=Path, required=True)
    t.add_argument("--output-dir", type=Path, required=True)
    t.add_argument("--resume-from", type=Path)
    t.add_argument("--max-steps", type=int, default=40)
    t.add_argument("--eval-every", type=int, default=10)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--learning-rate", type=float, default=0.001)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    t.add_argument("--context-size", type=int, default=64)
    t.add_argument("--d-model", type=int, default=96)
    t.add_argument("--n-heads", type=int, default=4)
    t.add_argument("--n-layers", type=int, default=2)
    t.add_argument("--val-windows", type=int, default=8)
    a = sub.add_parser("academy-train", help="teach K0 from answer-keyed lesson exercises; candidate only")
    a.add_argument("--research-only", action="store_true", help="explicit historical K0 experiment; never advances curriculum")
    a.add_argument("--train-exercises", type=Path, required=True)
    a.add_argument("--val-exercises", type=Path, required=True)
    a.add_argument("--output-dir", type=Path, required=True)
    a.add_argument("--max-steps", type=int, default=100)
    a.add_argument("--eval-every", type=int, default=20)
    a.add_argument("--batch-size", type=int, default=4)
    a.add_argument("--learning-rate", type=float, default=0.001)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    a.add_argument("--context-size", type=int, default=256)
    a.add_argument("--d-model", type=int, default=96)
    a.add_argument("--n-heads", type=int, default=4)
    a.add_argument("--n-layers", type=int, default=2)
    ae = sub.add_parser("academy-evaluate", help="score public K0 exercises; NOT a protected exam")
    ae.add_argument("--checkpoint", required=True)
    ae.add_argument("--exercises", type=Path, required=True)
    ae.add_argument("--split", choices=["diagnostic", "validation"], required=True)
    ae.add_argument("--max-answer-bytes", type=int, default=24)
    g = sub.add_parser("generate", help="run independent model checkpoint without a teacher")
    g.add_argument("--checkpoint", required=True)
    g.add_argument("--prompt", required=True)
    g.add_argument("--max-new-tokens", type=int, default=80)
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--sample", action="store_true")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    e = sub.add_parser("evaluate", help="read-only held-out loss and accuracy")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--data-file", type=Path, required=True)
    e.add_argument("--windows", type=int, default=8)
    i = sub.add_parser("inspect", help="checkpoint metadata without loading arbitrary pickle code")
    i.add_argument("--checkpoint", required=True)
    # M001 read-side memory: never a substitute for the accepted native student.
    reading = sub.add_parser("read", help="archive a passage and create temporary sketches; no factual claims")
    reading.add_argument("--file", type=Path, required=True)
    reading.add_argument("--source", required=True)
    reading.add_argument("--purpose", default="observe")
    reading.add_argument("--db", type=Path, default=Path("output/reading.sqlite"))
    for name, help_text in [
        ("recall", "closed-book temporary notes without source text"),
        ("review-reading", "explicitly reread source to repair one note gap"),
        ("reading-patterns", "propose shared surface patterns, never facts"),
    ]:
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--source", required=True)
        cmd.add_argument("--db", type=Path, default=Path("output/reading.sqlite"))
    inspect_reading = sub.add_parser("inspect-reading", help="audit an original observation and provenance")
    inspect_reading.add_argument("--id", required=True, type=int)
    inspect_reading.add_argument("--db", type=Path, default=Path("output/reading.sqlite"))
    ask_reading = sub.add_parser("ask-reading", help="query direct source assertions, always cite or abstain")
    ask_reading.add_argument("--question", required=True)
    ask_reading.add_argument("--source", help="optional source ID; default searches all read documents")
    ask_reading.add_argument("--db", type=Path, default=Path("output/reading.sqlite"))
    study_reading = sub.add_parser("study-reading", help="read, recall, compare, optionally review and query")
    study_reading.add_argument("--file", required=True, type=Path)
    study_reading.add_argument("--source", required=True)
    study_reading.add_argument("--purpose", default="observe")
    study_reading.add_argument("--question", help="optional evidence-based question")
    study_reading.add_argument("--review", action="store_true", help="explicitly reopen source after closed recall")
    study_reading.add_argument("--db", type=Path, default=Path("output/reading.sqlite"))
    study_reading.add_argument("--compare", action="store_true", help="add reasoned provisional comparison pass")
    compare_reading = sub.add_parser("compare-reading", help="explain why stored observations share patterns")
    compare_reading.add_argument("--source", help="optional source filter, default compares all sources")
    compare_reading.add_argument("--limit", type=int, default=40)
    compare_reading.add_argument("--db", type=Path, default=Path("output/reading.sqlite"))
    rehearsal = sub.add_parser("reading-train", help="scratch-only native reading reconstruction (NOT Academy progression)")
    rehearsal.add_argument("--db", type=Path, required=True)
    rehearsal.add_argument("--train-sources", nargs="+", required=True)
    rehearsal.add_argument("--val-sources", nargs="+", required=True)
    rehearsal.add_argument("--output-dir", type=Path, required=True)
    rehearsal.add_argument("--research-only", action="store_true", help="mandatory: candidate is not an accepted student")
    rehearsal.add_argument("--steps", type=int, default=120)
    rehearsal.add_argument("--seed", type=int, default=17)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.cmd == "foundation-train":
        from ..training.lessons import run_foundations
        run_foundations(args.output_dir, args.max_steps)
    elif args.cmd == "foundation-repair":
        from ..training.lessons import repair_comparison
        repair_comparison(args.parent, args.output_dir, args.max_steps)
    elif args.cmd == "foundation-scaffold":
        from ..training.scaffolds import train_scaffolds
        train_scaffolds(args.parent,args.data_dir,args.output_dir,args.audit,args.max_steps)
    elif args.cmd == "doctor":
        print(json.dumps(run_doctor(), indent=2, default=str))
    elif args.cmd == "train":
        keys = set(TrainOptions.__dataclass_fields__)
        obj = {k: v for k, v in vars(args).items() if k.replace("-", "_") in keys}
        report = train(TrainOptions(**obj))
        print(json.dumps({"output_dir": str(args.output_dir), "status": report["status"],
                          "steps": report["completed_steps"]}, indent=2))
    elif args.cmd == "academy-train":
        opts = {k: v for k, v in vars(args).items() if k in AcademyTrainOptions.__dataclass_fields__}
        report = train_academy_k0(AcademyTrainOptions(**opts))
        print(json.dumps({"status": report["status"], "checkpoint": report["candidate_checkpoint"],
                          "steps": report["new_optimizer_steps"]}, indent=2))
    elif args.cmd == "academy-evaluate":
        state = load_checkpoint(args.checkpoint)
        if state.get("academy", {}).get("lesson_id") != "K0":
            raise ValueError("academy-evaluate requires a native K0 Academy checkpoint")
        records = load_exercises(args.exercises, lesson_id="K0", split=args.split)
        if file_sha256(args.exercises) == state["data"]["train_sha256"]:
            raise ValueError("refusing to score training exercises as evaluation")
        model = model_from_checkpoint(state, torch.device("cpu"))
        result = evaluate_exercises(model, records, max_answer_bytes=args.max_answer_bytes)
        print(json.dumps({"checkpoint_sha256": file_sha256(args.checkpoint),
                          "exercises_sha256": file_sha256(args.exercises),
                          "evaluation": result}, indent=2))
    elif args.cmd == "generate":
        print(generate(args.checkpoint, args.prompt, max_new_tokens=args.max_new_tokens,
                       temperature=args.temperature, greedy=not args.sample,
                       seed=args.seed, device=args.device))
    elif args.cmd == "inspect":
        p = Path(args.checkpoint)
        state = load_checkpoint(p)
        summary = {"schema": state["schema"], "step": state["step"],
                   "config": state["config"], "data": state["data"],
                   "sha256": file_sha256(p), "model_parameters": sum(x.numel() for x in state["model"].values())}
        print(json.dumps(summary, indent=2))
    elif args.cmd == "evaluate":
        checkpoint = load_checkpoint(args.checkpoint)
        data = args.data_file.read_bytes()
        if not data:
            raise ValueError("evaluation dataset cannot be empty")
        import hashlib
        if hashlib.sha256(data).hexdigest() in (checkpoint["data"]["train_sha256"], checkpoint["data"]["val_sha256"]):
            raise ValueError("refusing to score training or validation data as a new held-out evaluation")
        model = model_from_checkpoint(checkpoint, torch.device("cpu"))
        tokens = torch.tensor(ByteTokenizer().encode(data.decode("utf-8")), dtype=torch.long)
        print(json.dumps({"checkpoint": args.checkpoint, "data_sha256": hashlib.sha256(data).hexdigest(),
                          "metrics": evaluate(model, tokens, windows=args.windows)}, indent=2))
    elif args.cmd in {"read", "recall", "review-reading", "reading-patterns", "inspect-reading"}:
        from ..memory.continual import ReadingMemory
        reader = ReadingMemory(args.db)
        if args.cmd == "read":
            result = reader.read(args.file.read_text(encoding="utf-8"), args.source, args.purpose)
        elif args.cmd == "recall":
            result = reader.recall(args.source)
        elif args.cmd == "review-reading":
            result = reader.review(args.source)
        elif args.cmd == "reading-patterns":
            result = reader.discover(args.source)
        else:
            result = reader.inspect(args.id)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.cmd in {"ask-reading", "study-reading"}:
        from ..memory.evidence import EvidenceReader
        evidence = EvidenceReader(args.db)
        if args.cmd == "ask-reading":
            result = evidence.ask(args.question, source=args.source)
        else:
            result = evidence.study(args.file.read_text(encoding="utf-8"), args.source, args.purpose,
                                    question=args.question, review=args.review)
        if args.cmd == "study-reading" and args.compare:
            from ..memory.patterns import PatternComparator
            result["pattern_rationale"] = PatternComparator(args.db).compare(source=args.source)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.cmd == "compare-reading":
        from ..memory.patterns import PatternComparator
        result = PatternComparator(args.db).compare(source=args.source, max_examples=args.limit)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.cmd == "reading-train":
        from ..training.reading import ReadingTrainOptions, train_reading
        options = ReadingTrainOptions(
            database=args.db, train_sources=tuple(args.train_sources),
            val_sources=tuple(args.val_sources), output_dir=args.output_dir,
            research_only=args.research_only, seed=args.seed, steps=args.steps,
        )
        report = train_reading(options)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
