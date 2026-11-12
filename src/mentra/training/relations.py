"""K0.P1 relation-learning research: same student, compact symbol-pair notation."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from ..artifacts.checkpoints import (atomic_torch_save, file_sha256, load_checkpoint,
                                     model_from_checkpoint, training_state)
from ..curriculum.planner import require_teachable
from ..data.corpus import (RelationExample, load_foundation, load_relations,
                           reject_relation_overlap)
from ..modeling.transformer import MentraLM
from ..tokenization.byte import ByteTokenizer
from .foundation import score_foundation
from .trainer import _save_json, resolve_device


@dataclass(frozen=True)
class RelationOptions:
    train_file: Path
    val_file: Path
    output_dir: Path
    parent_checkpoint: Path
    p0_diagnostic: Path
    research_only: bool = False
    steps: int = 200
    eval_every: int = 20
    batch_size: int = 8
    learning_rate: float = 0.001
    seed: int = 42
    device: str = "cpu"


def relation_batch(examples: tuple[RelationExample, ...], context: int,
                   device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """One decisive response byte only: 1 means SAME; 0 means DIFFERENT."""
    if not examples:
        raise ValueError("empty equality batch")
    tok = ByteTokenizer()
    inputs = [tok.encode(ex.prefix) for ex in examples]
    if max(map(len, inputs)) > context:
        raise ValueError("relation input exceeds parent model context")
    width = max(map(len, inputs))
    x = torch.zeros((len(inputs), width), dtype=torch.long, device=device)
    y = torch.full((len(inputs), width), -100, dtype=torch.long, device=device)
    for i, (ids, ex) in enumerate(zip(inputs, examples)):
        x[i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        y[i, len(ids) - 1] = ord(ex.expected_next)
    return x, y


@torch.no_grad()
def score_relations(model: MentraLM, examples: tuple[RelationExample, ...]) -> dict:
    """True unforced next-byte outputs, answer-class recalls and trivial baselines."""
    if not examples:
        raise ValueError("empty equality evaluation")
    tok = ByteTokenizer()
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    records = []
    correct = 0
    losses: list[float] = []
    try:
        for ex in examples:
            ids = tok.encode(ex.prefix)
            if len(ids) > model.cfg.context_size:
                raise ValueError("relation input exceeds model context")
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits, _ = model(x)
            last = logits[0, -1]
            predicted = int(last.argmax().item())
            expected = ord(ex.expected_next)
            matched = predicted == expected
            correct += int(matched)
            losses.append(float(F.cross_entropy(
                last.unsqueeze(0), torch.tensor([expected], device=device)).item()))
            records.append({
                "id": ex.id, "split": ex.split, "cohort": ex.cohort,
                "prefix": ex.prefix, "expected": ex.expected_next,
                "actual": bytes([predicted]).decode("utf-8", errors="replace"),
                "actual_byte": predicted, "correct": matched,
            })
    finally:
        model.train(was_training)
    by_class = {}
    for label in ("0", "1"):
        group = [r for r in records if r["expected"] == label]
        by_class[label] = {"correct": sum(r["correct"] for r in group),
                           "total": len(group),
                           "recall": sum(r["correct"] for r in group) / len(group) if group else None}
    by_cohort = {}
    for name in sorted({r["cohort"] for r in records}):
        group = [r for r in records if r["cohort"] == name]
        by_cohort[name] = {"correct": sum(r["correct"] for r in group),
                           "total": len(group),
                           "accuracy": sum(r["correct"] for r in group) / len(group)}
    recalls = [v["recall"] for v in by_class.values() if v["recall"] is not None]
    return {
        "status": "public_development_research_not_sealed_or_graduated",
        "total": len(records), "correct": correct, "accuracy": correct / len(records),
        "balanced_accuracy": sum(recalls) / len(recalls),
        "per_class": by_class, "per_cohort": by_cohort,
        "constant_zero_baseline_accuracy": by_class["0"]["total"] / len(records),
        "answer_loss": sum(losses) / len(losses),
        "records": records,
    }


def train_relations(opts: RelationOptions) -> dict:
    """Native K0.P0 -> P1 experimental continuation; never promote without a sealed exam."""
    if not opts.research_only:
        require_teachable("K0.P1")  # blocked until independently accepted parent exists
    if min(opts.steps, opts.eval_every, opts.batch_size) < 1 or opts.learning_rate <= 0:
        raise ValueError("invalid equality training budget")
    if opts.output_dir.exists() and any(opts.output_dir.iterdir()):
        raise ValueError("relation output must be empty to preserve evidence")
    device = resolve_device(opts.device)
    parent = load_checkpoint(opts.parent_checkpoint)
    if parent.get("academy", {}).get("lesson_id") != "K0.P0":
        raise ValueError("same-student relation trial requires a K0.P0 parent checkpoint")
    if parent["academy"].get("accepted") is not False and opts.research_only:
        raise ValueError("research continuation expects a documented unaccepted P0 candidate")
    train = load_relations(opts.train_file, split="train")
    val = load_relations(opts.val_file, split="validation")
    reject_relation_overlap(train, val)
    for label, rows in (("training", train), ("validation", val)):
        positive = sum(ex.expected_next == "1" for ex in rows)
        if positive * 2 != len(rows):
            raise ValueError(f"{label} equality examples must be class balanced")
    train_symbols = {symbol for ex in train for symbol in (ex.left, ex.right)}
    val_symbols = {symbol for ex in val for symbol in (ex.left, ex.right)}
    if train_symbols & val_symbols:
        raise ValueError("validation symbols must be held out from P1 training")
    p0 = load_foundation(opts.p0_diagnostic, split="diagnostic")
    if file_sha256(opts.p0_diagnostic) in {
        parent["data"]["train_sha256"], parent["data"]["val_sha256"]
    }:
        raise ValueError("P0 retention probe must not reuse P0 teaching or validation file")
    model = model_from_checkpoint(parent, device)
    relation_batch(train + val, model.cfg.context_size, torch.device("cpu"))
    torch.manual_seed(opts.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts.learning_rate)
    p0_before = score_foundation(model, p0)
    relation_before = score_relations(model, val)
    data = {"stage": "K0.P1", "train_sha256": file_sha256(opts.train_file),
            "val_sha256": file_sha256(opts.val_file),
            "parent_sha256": file_sha256(opts.parent_checkpoint),
            "p0_probe_sha256": file_sha256(opts.p0_diagnostic),
            "train_examples": len(train), "validation_examples": len(val)}
    protocol = {"objective": "raw_symbol_pair_identity_next_byte_v1",
                "research_only": True, "seed": opts.seed, "batch_size": opts.batch_size,
                "learning_rate": opts.learning_rate}
    best_accuracy, best_loss, best_step = -1.0, math.inf, 0
    history: list[dict] = []
    started = time.monotonic()
    opts.output_dir.mkdir(parents=True, exist_ok=True)
    for step in range(1, opts.steps + 1):
        model.train()
        indices = torch.randint(len(train), (opts.batch_size,)).tolist()
        x, y = relation_batch(tuple(train[i] for i in indices),
                              model.cfg.context_size, device)
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite native equality training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % opts.eval_every == 0 or step == opts.steps:
            dev = score_relations(model, val)
            history.append({"step": step, "train_loss": float(loss.item()),
                            "development_accuracy": dev["accuracy"],
                            "development_balanced_accuracy": dev["balanced_accuracy"],
                            "development_loss": dev["answer_loss"]})
            if (dev["balanced_accuracy"], -dev["answer_loss"]) > (
                    best_accuracy, -best_loss):
                best_accuracy = dev["balanced_accuracy"]
                best_loss = dev["answer_loss"]
                best_step = step
                state = training_state(model=model, optimizer=optimizer, step=step,
                                       data=data, training=protocol, best_val_loss=best_loss)
                state["academy"] = {"lesson_id": "K0.P1", "accepted": False,
                                    "research_only": True,
                                    "parent_sha256": data["parent_sha256"]}
                atomic_torch_save(state, opts.output_dir / "candidate.pt")
    candidate = model_from_checkpoint(load_checkpoint(opts.output_dir / "candidate.pt"), device)
    p0_after = score_foundation(candidate, p0)
    report = {"status": "research_candidate_not_accepted", "stage": "K0.P1",
              "candidate_checkpoint": str(opts.output_dir / "candidate.pt"),
              "checkpoint_sha256": file_sha256(opts.output_dir / "candidate.pt"),
              "parent_sha256": data["parent_sha256"],
              "model_parameters": candidate.parameter_count(),
              "initial_p1_development_accuracy": relation_before["accuracy"],
              "initial_p1_development_balanced_accuracy": relation_before["balanced_accuracy"],
              "best_p1_development_balanced_accuracy": best_accuracy,
              "best_step": best_step, "p0_retention_before": p0_before["accuracy"],
              "p0_retention_after": p0_after["accuracy"],
              "steps": opts.steps, "example_presentations": opts.steps * opts.batch_size,
              "duration_seconds": round(time.monotonic() - started, 3),
              "data": data, "training": protocol, "history": history,
              "limits": "Research-only P0->P1; neither public pair accuracy nor P0 copying promotes mastery."}
    _save_json(report, opts.output_dir / "relation-report.json")
    return report
