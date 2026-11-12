"""Reproducible from-scratch native Mentra LM trainer; resumed models never reset weights."""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
import time

import torch
from torch.nn import functional as F

from .checkpoints import atomic_torch_save, load_checkpoint, model_from_checkpoint, training_state
from .datasets import Corpus, load_corpus, sample_batch
from .model import MentraLM, ModelConfig


@dataclass(frozen=True)
class TrainOptions:
    train_file: Path
    val_file: Path
    output_dir: Path
    max_steps: int = 40
    eval_every: int = 10
    batch_size: int = 8
    learning_rate: float = 0.001
    seed: int = 42
    device: str = "cpu"
    context_size: int = 64
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 2
    val_windows: int = 8
    resume_from: Path | None = None


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but no GPU is available")
    if value not in ("cpu", "cuda"):
        raise ValueError("device must be cpu, cuda or auto")
    return torch.device(value)


@torch.no_grad()
def evaluate(model: MentraLM, data: torch.Tensor, *, windows: int = 8) -> dict:
    """Fixed validation windows do not consume training RNG state."""
    model.eval()
    context = model.cfg.context_size
    if len(data) <= context or windows < 1:
        raise ValueError("validation data too short or windows invalid")
    max_start = len(data) - context - 1
    starts = torch.linspace(0, max_start, steps=windows).long().unique().tolist()
    losses: list[float] = []
    correct = total = 0
    device = next(model.parameters()).device
    for start in starts:
        x = data[start:start + context].unsqueeze(0).to(device)
        y = data[start + 1:start + context + 1].unsqueeze(0).to(device)
        logits, _ = model(x)
        losses.append(float(F.cross_entropy(logits.flatten(0, 1), y.flatten()).item()))
        correct += int((logits.argmax(dim=-1) == y).sum().item())
        total += y.numel()
    return {"loss": sum(losses) / len(losses), "next_byte_accuracy": correct / total,
            "evaluated_tokens": total, "windows": len(starts)}


def _save_json(payload: dict, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                         prefix=".mentra-report-", suffix=".json", delete=False) as f:
            name = f.name
            json.dump(payload, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, target)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def train(opts: TrainOptions) -> dict:
    if min(opts.max_steps, opts.eval_every, opts.batch_size, opts.val_windows) < 1 or opts.learning_rate <= 0:
        raise ValueError("steps, evaluation interval, batch size, windows and learning rate must be positive")
    device = resolve_device(opts.device)
    cfg = ModelConfig(context_size=opts.context_size, d_model=opts.d_model,
                      n_heads=opts.n_heads, n_layers=opts.n_layers)
    corpus: Corpus = load_corpus(opts.train_file, opts.val_file, cfg.context_size)
    data_meta = {"train_sha256": corpus.train_sha256, "val_sha256": corpus.val_sha256,
                 "train_bytes": corpus.train_bytes, "val_bytes": corpus.val_bytes}
    hyper = {"seed": opts.seed, "batch_size": opts.batch_size, "learning_rate": opts.learning_rate,
             "context_size": cfg.context_size, "n_heads": cfg.n_heads, "n_layers": cfg.n_layers,
             "d_model": cfg.d_model, "val_windows": opts.val_windows}
    started = time.monotonic()
    best_loss = math.inf
    previous_step = 0
    previous_metrics: list[dict] = []
    if opts.resume_from is not None:
        if opts.resume_from.resolve() != (opts.output_dir / "latest.pt").resolve():
            raise ValueError("resume must use output_dir/latest.pt; move the whole run folder together")
        if not (opts.output_dir / "best.pt").is_file():
            raise ValueError("resume requires previous best.pt as well as latest.pt")
        previous = load_checkpoint(opts.resume_from)
        if previous["config"] != asdict(cfg) or previous["data"] != data_meta or previous["training"] != hyper:
            raise ValueError("resume rejected: model, data hashes or training protocol changed")
        model = model_from_checkpoint(previous, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=opts.learning_rate)
        optimizer.load_state_dict(previous["optimizer"])
        torch.set_rng_state(previous["cpu_rng_state"])
        if device.type == "cuda":
            states = previous.get("cuda_rng_state", [])
            if not states:
                raise ValueError("CUDA resume needs saved CUDA RNG states")
            torch.cuda.set_rng_state_all(states)
        best_loss = float(previous["best_val_loss"])
        previous_step = previous["step"]
        if previous_step >= opts.max_steps:
            raise ValueError("resume target max_steps must exceed completed checkpoint step")
        report_path = opts.output_dir / "report.json"
        if report_path.is_file():
            old_report = json.loads(report_path.read_text(encoding="utf-8"))
            if (old_report.get("schema") != "mentra.train-report.v1"
                    or old_report.get("completed_steps") != previous_step
                    or old_report.get("data") != data_meta
                    or old_report.get("training") != hyper):
                raise ValueError("resume rejected: prior report does not match latest checkpoint")
            previous_metrics = old_report["validation"]
    else:
        torch.manual_seed(opts.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(opts.seed)
        model = MentraLM(cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=opts.learning_rate)
    opts.output_dir.mkdir(parents=True, exist_ok=True)
    metrics: list[dict] = list(previous_metrics)
    best_checkpoint = opts.output_dir / "best.pt"
    latest_checkpoint = opts.output_dir / "latest.pt"
    for step in range(previous_step + 1, opts.max_steps + 1):
        model.train()
        x, y = sample_batch(corpus.train, batch_size=opts.batch_size, context=cfg.context_size, device=device)
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training loss — refusing checkpoint export")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 1 or step % opts.eval_every == 0 or step == opts.max_steps:
            val = evaluate(model, corpus.val, windows=opts.val_windows)
            if not math.isfinite(val["loss"]):
                raise RuntimeError("nonfinite validation loss — refusing checkpoint export")
            improved = val["loss"] < best_loss
            if improved:
                best_loss = val["loss"]
            record = {"step": step, "train_loss": float(loss.item()), **val,
                      "best_val_loss_so_far": best_loss}
            metrics.append(record)
            ckpt = training_state(model=model, optimizer=optimizer, step=step,
                                  data=data_meta, training=hyper, best_val_loss=best_loss)
            if improved:
                atomic_torch_save(ckpt, best_checkpoint)
            # Save resume state at every eval, including the final step.
            atomic_torch_save(ckpt, latest_checkpoint)
            print(json.dumps({"event": "validation", **record}), flush=True)
    report = {"status": "completed_development_run_not_official_release", "schema": "mentra.train-report.v1",
              "model": asdict(cfg), "model_parameters": model.parameter_count(),
              "data": data_meta, "training": hyper, "device": str(device),
              "started_from_step": previous_step, "completed_steps": opts.max_steps,
              "new_optimizer_steps": opts.max_steps - previous_step,
              "total_optimizer_steps": opts.max_steps,
              "new_sample_presentations": (opts.max_steps - previous_step) * opts.batch_size,
              "duration_seconds": round(time.monotonic() - started, 3),
              "validation": metrics, "best_validation_loss": best_loss,
              "latest_checkpoint": str(latest_checkpoint), "best_checkpoint": str(best_checkpoint),
              "limitations": "Byte-level small model; next-byte loss does not show useful language reasoning. No test set opened."}
    _save_json(report, opts.output_dir / "report.json")
    return report
