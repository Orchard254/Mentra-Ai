"""One maintained CLI for native model training, evaluation and inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .. import __version__
from ..artifacts.checkpoints import file_sha256, load_checkpoint, model_from_checkpoint
from ..infrastructure.doctor import run_doctor
from ..inference.generate import generate
from ..training.trainer import TrainOptions, train
from ..evaluation.metrics import evaluate
from ..tokenization.byte import ByteTokenizer
import torch


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mentra", description="Original native Mentra model development CLI")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check actual in-memory neural training, no external network")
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
    elif args.cmd == "train":
        keys = set(TrainOptions.__dataclass_fields__)
        obj = {k: v for k, v in vars(args).items() if k.replace("-", "_") in keys}
        report = train(TrainOptions(**obj))
        print(json.dumps({"output_dir": str(args.output_dir), "status": report["status"],
                          "steps": report["completed_steps"]}, indent=2))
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
