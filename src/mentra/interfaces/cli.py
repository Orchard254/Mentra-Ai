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
from ..data.corpus import load_exercises, load_foundation
from ..curriculum.planner import stage_status
from ..training.foundation import FoundationOptions, train_foundation, score_foundation
from ..training.relations import RelationOptions, train_relations, score_relations
from ..data.corpus import load_relations
import torch


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mentra", description="Original native Mentra model development CLI")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check actual in-memory neural training, no external network")
    sub.add_parser("academy-plan", help="show enforced prerequisite order and readiness")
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
    a.add_argument("--research-only", action="store_true",
                   help="reproduce obsolete English-first K0 experiments; never graduation")
    f = sub.add_parser("academy-foundation-train", help="train first raw-symbol lesson K0.P0 only")
    f.add_argument("--train-file", type=Path, required=True)
    f.add_argument("--val-file", type=Path, required=True)
    f.add_argument("--output-dir", type=Path, required=True)
    f.add_argument("--steps", type=int, default=100)
    f.add_argument("--eval-every", type=int, default=20)
    f.add_argument("--batch-size", type=int, default=8)
    f.add_argument("--learning-rate", type=float, default=0.001)
    f.add_argument("--seed", type=int, default=42)
    f.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    f.add_argument("--context-size", type=int, default=16)
    f.add_argument("--d-model", type=int, default=32)
    f.add_argument("--n-heads", type=int, default=4)
    f.add_argument("--n-layers", type=int, default=1)
    f.add_argument("--stage", default="K0.P0")
    fe = sub.add_parser("academy-foundation-evaluate", help="read-only primitive continuation checks")
    fe.add_argument("--checkpoint", type=Path, required=True)
    fe.add_argument("--data-file", type=Path, required=True)
    fe.add_argument("--split", choices=["validation", "diagnostic"], required=True)
    rt = sub.add_parser("academy-relation-train", help="research-only same-weight P0 to SAME/DIFFERENT P1 trial")
    rt.add_argument("--train-file", type=Path, required=True)
    rt.add_argument("--val-file", type=Path, required=True)
    rt.add_argument("--output-dir", type=Path, required=True)
    rt.add_argument("--parent-checkpoint", type=Path, required=True)
    rt.add_argument("--p0-diagnostic", type=Path, required=True)
    rt.add_argument("--research-only", action="store_true", help="explicit unaccepted-parent research, not advancement")
    rt.add_argument("--steps", type=int, default=200)
    rt.add_argument("--eval-every", type=int, default=20)
    rt.add_argument("--batch-size", type=int, default=8)
    rt.add_argument("--learning-rate", type=float, default=0.001)
    rt.add_argument("--seed", type=int, default=42)
    rt.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    re = sub.add_parser("academy-relation-evaluate", help="development-only SAME/DIFFERENT exact outputs")
    re.add_argument("--checkpoint", type=Path, required=True)
    re.add_argument("--data-file", type=Path, required=True)
    re.add_argument("--split", choices=["validation", "diagnostic"], required=True)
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
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.cmd == "doctor":
        print(json.dumps(run_doctor(), indent=2, default=str))
    elif args.cmd == "academy-plan":
        print(json.dumps({"status": "prerequisites_enforced", "stages": stage_status()}, indent=2))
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
    elif args.cmd == "academy-foundation-train":
        options = {k: v for k, v in vars(args).items() if k in FoundationOptions.__dataclass_fields__}
        report = train_foundation(FoundationOptions(**options))
        print(json.dumps({"status": report["status"], "checkpoint": report["checkpoint"],
                          "best_development_accuracy": report["best_development_accuracy"]}, indent=2))
    elif args.cmd == "academy-foundation-evaluate":
        state = load_checkpoint(args.checkpoint)
        if state.get("academy", {}).get("lesson_id") != "K0.P0":
            raise ValueError("foundation scoring requires a native K0.P0 checkpoint")
        raw_hash = file_sha256(args.data_file)
        if args.split == "validation" and raw_hash != state["data"]["val_sha256"]:
            raise ValueError("validation data hash differs from trained checkpoint")
        if args.split == "diagnostic" and raw_hash in {
            state["data"]["train_sha256"], state["data"]["val_sha256"]
        }:
            raise ValueError("diagnostic data may not reuse training or validation files")
        examples = load_foundation(args.data_file, split=args.split)
        student = model_from_checkpoint(state, torch.device("cpu"))
        result = score_foundation(student, examples)
        print(json.dumps({"checkpoint_sha256": file_sha256(args.checkpoint),
                          "data_sha256": raw_hash, "evaluation": result}, indent=2))
    elif args.cmd == "academy-relation-train":
        options = {k: v for k, v in vars(args).items() if k in RelationOptions.__dataclass_fields__}
        result = train_relations(RelationOptions(**options))
        print(json.dumps({"status": result["status"], "checkpoint": result["candidate_checkpoint"],
                          "best_p1_development_balanced_accuracy": result["best_p1_development_balanced_accuracy"],
                          "p0_retention_after": result["p0_retention_after"]}, indent=2))
    elif args.cmd == "academy-relation-evaluate":
        state = load_checkpoint(args.checkpoint)
        if state.get("academy", {}).get("lesson_id") != "K0.P1":
            raise ValueError("relation evaluation requires a K0.P1 research checkpoint")
        file_hash = file_sha256(args.data_file)
        if args.split == "validation" and file_hash != state["data"]["val_sha256"]:
            raise ValueError("relation validation input has unexpected hash")
        if args.split == "diagnostic" and file_hash in {
            state["data"]["train_sha256"], state["data"]["val_sha256"]
        }:
            raise ValueError("relation diagnostic may not reuse train or validation")
        examples = load_relations(args.data_file, split=args.split)
        model = model_from_checkpoint(state, torch.device("cpu"))
        print(json.dumps({"checkpoint_sha256": file_sha256(args.checkpoint),
                          "data_sha256": file_hash, "evaluation": score_relations(model, examples)},
                         indent=2))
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
