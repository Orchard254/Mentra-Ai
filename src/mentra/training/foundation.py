"""First Academy foundation: native neural next-symbol learning before any English instructions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from ..artifacts.checkpoints import atomic_torch_save, file_sha256, training_state
from ..curriculum.planner import require_teachable
from ..data.corpus import FoundationExample, load_foundation, reject_foundation_overlap
from ..modeling.transformer import MentraLM, ModelConfig
from ..tokenization.byte import ByteTokenizer
from .trainer import _save_json, resolve_device


@dataclass(frozen=True)
class FoundationOptions:
    train_file: Path
    val_file: Path
    output_dir: Path
    steps: int = 100
    eval_every: int = 20
    batch_size: int = 8
    learning_rate: float = 0.001
    seed: int = 42
    device: str = "cpu"
    context_size: int = 16
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 1
    stage: str = "K0.P0"


def foundation_batch(examples: tuple[FoundationExample, ...], context: int,
                     device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict one next symbol from a raw prefix; mask every input/pad label."""
    if not examples:
        raise ValueError("foundation batch is empty")
    tok = ByteTokenizer()
    sequences = [tok.encode(x.prefix) for x in examples]
    if max(map(len, sequences)) > context:
        raise ValueError("raw symbol prefix exceeds context size")
    width = max(map(len, sequences))
    inputs = torch.zeros((len(examples), width), dtype=torch.long, device=device)
    targets = torch.full((len(examples), width), -100, dtype=torch.long, device=device)
    for i, (record, ids) in enumerate(zip(examples, sequences)):
        inputs[i, :len(ids)] = torch.tensor(ids, device=device)
        targets[i, len(ids) - 1] = tok.encode(record.expected_next)[0]
    return inputs, targets


@torch.no_grad()
def score_foundation(model: MentraLM, examples: tuple[FoundationExample, ...]) -> dict:
    """Actual next-symbol accuracy and simple last-symbol-copy control, read-only."""
    if not examples:
        raise ValueError("cannot score empty foundation set")
    was_training = model.training
    model.eval()
    right = baseline_right = 0
    losses = []
    detail = []
    device = next(model.parameters()).device
    tok = ByteTokenizer()
    try:
        for ex in examples:
            x = torch.tensor([tok.encode(ex.prefix)], dtype=torch.long, device=device)
            logits, _ = model(x)
            scores = logits[0, -1]
            answer = int(tok.encode(ex.expected_next)[0])
            prediction = int(scores.argmax().item())
            loss = float(F.cross_entropy(scores[None, :], torch.tensor([answer], device=device)).item())
            losses.append(loss)
            matched = prediction == answer
            right += int(matched)
            baseline_right += int(ex.prefix[-1] == ex.expected_next)
            detail.append({"id": ex.id, "prefix": ex.prefix, "expected_next": ex.expected_next,
                           "actual_next": bytes([prediction]).decode("utf-8", errors="replace"),
                           "actual_byte": prediction, "correct": matched})
    finally:
        model.train(was_training)
    return {
        "total": len(examples), "correct": right, "accuracy": right / len(examples),
        "answer_loss": sum(losses) / len(losses),
        "copy_last_baseline_accuracy": baseline_right / len(examples),
        "records": detail,
        "status": "public_development_only_not_pattern_mastery",
    }


def train_foundation(opts: FoundationOptions) -> dict:
    """Train origin-stage candidate only. NEVER graduate or unlock a higher stage."""
    require_teachable(opts.stage)
    if min(opts.steps, opts.eval_every, opts.batch_size) < 1 or opts.learning_rate <= 0:
        raise ValueError("foundation steps, intervals, batch size and learning rate must be positive")
    if opts.output_dir.exists() and any(opts.output_dir.iterdir()):
        raise ValueError("foundation output must be empty to preserve prior evidence")
    device = resolve_device(opts.device)
    train = load_foundation(opts.train_file, split="train")
    val = load_foundation(opts.val_file, split="validation")
    reject_foundation_overlap(train, val)
    cfg = ModelConfig(context_size=opts.context_size, d_model=opts.d_model,
                      n_heads=opts.n_heads, n_layers=opts.n_layers)
    foundation_batch(train + val, cfg.context_size, torch.device("cpu"))
    torch.manual_seed(opts.seed)
    model = MentraLM(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts.learning_rate)
    data = {"stage": opts.stage, "train_sha256": file_sha256(opts.train_file),
            "val_sha256": file_sha256(opts.val_file),
            "train_examples": len(train), "validation_examples": len(val)}
    protocol = {"objective": "raw_next_symbol_response_only_v1", "seed": opts.seed,
                "learning_rate": opts.learning_rate, "batch_size": opts.batch_size,
                "config": asdict(cfg)}
    best_accuracy, best_loss, best_step = -1.0, math.inf, 0
    history = []
    started = time.monotonic()
    opts.output_dir.mkdir(parents=True, exist_ok=True)
    for step in range(1, opts.steps + 1):
        model.train()
        indices = torch.randint(len(train), (opts.batch_size,)).tolist()
        x, y = foundation_batch(tuple(train[i] for i in indices), cfg.context_size, device)
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite foundation training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 1 or step % opts.eval_every == 0 or step == opts.steps:
            score = score_foundation(model, val)
            if not math.isfinite(score["answer_loss"]):
                raise RuntimeError("nonfinite foundation development loss")
            history.append({"step": step, "train_loss": float(loss.item()),
                            "validation_accuracy": score["accuracy"],
                            "validation_loss": score["answer_loss"]})
            if (score["accuracy"], -score["answer_loss"]) > (best_accuracy, -best_loss):
                best_accuracy, best_loss, best_step = score["accuracy"], score["answer_loss"], step
                checkpoint = training_state(model=model, optimizer=optimizer, step=step,
                                            data=data, training=protocol, best_val_loss=best_loss)
                checkpoint["academy"] = {"lesson_id": opts.stage, "accepted": False,
                                         "parent_sha256": None, "scope": "primitive_copy_candidate"}
                atomic_torch_save(checkpoint, opts.output_dir / "candidate.pt")
    report = {"status": "candidate_only_not_graduated", "stage": opts.stage,
              "checkpoint": str(opts.output_dir / "candidate.pt"),
              "checkpoint_sha256": file_sha256(opts.output_dir / "candidate.pt"),
              "model_parameters": model.parameter_count(), "data": data, "training": protocol,
              "best_development_accuracy": best_accuracy, "best_step": best_step,
              "last_symbol_copy_baseline": 1.0, "steps": opts.steps,
              "example_presentations": opts.steps * opts.batch_size,
              "duration_seconds": round(time.monotonic() - started, 3), "history": history,
              "limits": "P0 tests raw copying, not general pattern discovery, counting or alphabet order."}
    _save_json(report, opts.output_dir / "foundation-report.json")
    return report
