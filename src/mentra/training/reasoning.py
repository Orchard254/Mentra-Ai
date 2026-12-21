"""T4-first, full-trajectory supervised training for Mentra Dataset 01."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ..artifacts.language import weights_digest
from ..data.reasoning import PHASES, encode_trajectory
from ..modeling.language import LanguageConfig, LanguageModel
from ..tokenization.bpe import ByteBPE
from .reasoning_runtime import (
    _atomic_torch_save,
    _attention_context,
    _autocast,
    _load_checkpoint,
    _evaluate,
    _phase_loss,
    _optimizer_to_device,
    _scheduled_learning_rate,
    preflight_t4,
)


@dataclass(frozen=True)
class ReasoningOptions:
    profile: str = "reasoning"
    epochs: int = 5
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-4
    warmup_fraction: float = 0.02
    final_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    clip_norm: float = 1.0
    seed: int = 42
    checkpoint_every_updates: int = 25
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 0.001
    max_runtime_seconds: float = 18000.0
    require_t4: bool = True

    def __post_init__(self) -> None:
        if self.profile not in {"reasoning", "smoke"}:
            raise ValueError("reasoning trainer supports only reasoning or disposable smoke profiles")
        if min(self.epochs, self.gradient_accumulation_steps, self.checkpoint_every_updates,
               self.early_stopping_patience) < 1:
            raise ValueError("training counts must be positive")
        if not 1e-5 <= self.learning_rate <= 3e-3:
            raise ValueError("learning rate outside supported range")
        if (self.warmup_fraction, self.final_lr_ratio) != (0.02, 0.1):
            raise ValueError("learning-rate schedule differs from the locked V2 cosine schedule")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("invalid weight decay")
        if not math.isfinite(self.clip_norm) or self.clip_norm <= 0:
            raise ValueError("invalid gradient clipping threshold")
        if not math.isfinite(self.early_stopping_min_delta) or self.early_stopping_min_delta < 0:
            raise ValueError("invalid early stopping delta")
        if not math.isfinite(self.max_runtime_seconds) or self.max_runtime_seconds <= 0:
            raise ValueError("invalid runtime budget")
        if self.profile == "reasoning" and not self.require_t4:
            raise ValueError("canonical reasoning training must require an NVIDIA T4")
        if self.profile == "smoke" and self.require_t4:
            raise ValueError("disposable smoke training must not claim T4 execution")


def _payload(model, optimizer, scaler, options, tokenizer, manifest_sha256, epoch, cursor, order,
             global_step, history, best_dev, patience, phase_sums, epoch_examples, initial_hash, preflight):
    return {
        "schema": "mentra-reasoning-training-v1",
        "config": asdict(model.cfg),
        "tokenizer_sha256": tokenizer.sha256,
        "manifest_sha256": manifest_sha256,
        "protocol": asdict(options),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else {},
        "epoch": epoch,
        "cursor": cursor,
        "order": order,
        "global_step": global_step,
        "loss_history": history,
        "best_development_loss": best_dev,
        "early_stopping_patience_count": patience,
        "epoch_phase_sums": phase_sums,
        "epoch_examples": epoch_examples,
        "initial_weights_sha256": initial_hash,
        "preflight": preflight,
        "torch_version": torch.__version__,
    }


def train_reasoning(train_records: list[dict], development_records: list[dict], tokenizer: ByteBPE,
                    output: str | Path, options: ReasoningOptions = ReasoningOptions(), *,
                    manifest_sha256: str, resume_from: str | Path | None = None) -> dict:
    """Train complete six-phase trajectories; held-out test is never accepted here."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not train_records or not development_records:
        raise ValueError("reasoning training requires TRAIN and DEVELOPMENT records")
    if len({row["record_id"] for row in train_records}) != len(train_records):
        raise ValueError("duplicate record IDs inside TRAIN")
    if len({row["record_id"] for row in development_records}) != len(development_records):
        raise ValueError("duplicate record IDs inside DEVELOPMENT")
    if {row["record_id"] for row in train_records} & {row["record_id"] for row in development_records}:
        raise ValueError("record leakage between TRAIN and DEVELOPMENT")
    if {row["source_document"] for row in train_records} & {row["source_document"] for row in development_records}:
        raise ValueError("source-document leakage between TRAIN and DEVELOPMENT")

    cfg = LanguageConfig.reasoning() if options.profile == "reasoning" else LanguageConfig.smoke()
    if options.profile == "reasoning":
        if tokenizer.vocab_size != 4096 or tokenizer.sha256 != (
            "f69101d4764a8cbd4f7e84dae84df17c2c46d57923c44f5b70abc371481f36ad"
        ):
            raise ValueError("canonical Dataset 01 requires its exact frozen 4,096-token BPE")
        preflight = preflight_t4(context_size=cfg.context_size)
        device = torch.device("cuda:0")
    else:
        preflight = {"status": "disposable_smoke_only", "canonical_initialized": False}
        device = torch.device("cpu")

    train_examples = [encode_trajectory(row, tokenizer, context_size=cfg.context_size) for row in train_records]
    dev_examples = [encode_trajectory(row, tokenizer, context_size=cfg.context_size) for row in development_records]
    if any(len(example.input_ids) < 2 for example in train_examples + dev_examples):
        raise ValueError("empty reasoning trajectory after tokenization")

    torch.manual_seed(options.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(options.seed)
    generator = torch.Generator(device="cpu").manual_seed(options.seed)
    model = LanguageModel(cfg).to(device)
    model.gradient_checkpointing = device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate,
                                 betas=(0.9, 0.95), eps=1e-8, weight_decay=options.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda") if device.type == "cuda" else None
    initial_hash = weights_digest(model)
    epoch, cursor, order, global_step = 1, 0, [], 0
    history = []
    best_dev = float("inf")
    patience = 0
    phase_sums = [0.0] * len(PHASES)
    epoch_examples = 0

    if resume_from is not None:
        if Path(resume_from).name != 'latest.pt':
            raise ValueError('resume only from the latest integrity-checked checkpoint')
        state = _load_checkpoint(Path(resume_from))
        expected = (asdict(cfg), tokenizer.sha256, manifest_sha256, asdict(options))
        actual = (state["config"], state["tokenizer_sha256"], state["manifest_sha256"], state["protocol"])
        if actual != expected:
            raise ValueError("resume checkpoint model/tokenizer/dataset/training protocol mismatch")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        _optimizer_to_device(optimizer, device)
        if scaler is not None:
            scaler.load_state_dict(state["scaler"])
        epoch, cursor, order, global_step = state["epoch"], state["cursor"], state["order"], state["global_step"]
        history, best_dev = state["loss_history"], state["best_development_loss"]
        patience = state["early_stopping_patience_count"]
        phase_sums, epoch_examples = state["epoch_phase_sums"], state["epoch_examples"]
        initial_hash = state["initial_weights_sha256"]
        generator.set_state(state["sampler_rng"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])

    latest_path = output / "latest.pt"
    if resume_from is None and (latest_path.exists() or (output / "best.pt").exists()):
        raise ValueError("reasoning output already contains a run; resume from latest.pt instead")
    latest_sha = (latest_path.with_suffix(latest_path.suffix + ".sha256").read_text(encoding="ascii").strip()
                  if latest_path.is_file() and latest_path.with_suffix(latest_path.suffix + ".sha256").is_file()
                  else None)
    if epoch > options.epochs or patience >= options.early_stopping_patience:
        report = {
            "status": "candidate_only",
            "best_checkpoint": str(output / "best.pt"),
            "latest_checkpoint": str(latest_path),
            "latest_checkpoint_sha256": latest_sha,
            "epochs_completed": len(history),
            "global_step": global_step,
            "best_development_loss": best_dev,
            "loss_history": history,
            "preflight": preflight,
            "heldout_test_used": False,
            "initial_weights_sha256": initial_hash,
        }
        (output / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    started = time.perf_counter()
    updates_per_epoch = math.ceil(len(train_examples) / options.gradient_accumulation_steps)
    total_updates = updates_per_epoch * options.epochs
    updates_since_checkpoint = 0
    while epoch <= options.epochs:
        if not order:
            order = torch.randperm(len(train_examples), generator=generator).tolist()
            cursor = 0
        while cursor < len(order):
            if time.perf_counter() - started >= options.max_runtime_seconds:
                state = _payload(model, optimizer, scaler, options, tokenizer, manifest_sha256,
                                 epoch, cursor, order, global_step, history, best_dev, patience,
                                 phase_sums, epoch_examples, initial_hash, preflight)
                state.update({"sampler_rng": generator.get_state(), "cpu_rng": torch.get_rng_state(),
                              "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
                digest = _atomic_torch_save(state, output / "latest.pt")
                report = {"status": "interrupted_checkpointed", "checkpoint": str(output / "latest.pt"),
                          "checkpoint_sha256": digest, "epoch": epoch, "cursor": cursor,
                          "global_step": global_step, "preflight": preflight}
                (output / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                return report

            group = order[cursor:cursor + options.gradient_accumulation_steps]
            current_lr = _scheduled_learning_rate(global_step + 1, total_updates, options)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = current_lr
            optimizer.zero_grad(set_to_none=True)
            group_phase_sums = [0.0] * len(PHASES)
            for record_index in group:
                example = train_examples[record_index]
                x = torch.tensor(example.input_ids, dtype=torch.long, device=device).unsqueeze(0)
                y = torch.tensor(example.target_ids, dtype=torch.long, device=device)
                phase_ids = torch.tensor(example.phase_ids, dtype=torch.long, device=device)
                model.train()
                with _attention_context(device):
                    with _autocast(device):
                        logits, _ = model(x)
                        loss, phase_values = _phase_loss(logits[0], y, phase_ids)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"non-finite loss on {example.record_id}")
                scaled_loss = loss / len(group)
                if scaler is None:
                    scaled_loss.backward()
                else:
                    scaler.scale(scaled_loss).backward()
                for index, value in enumerate(phase_values):
                    group_phase_sums[index] += value
                del logits, loss, x, y, phase_ids
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), options.clip_norm, error_if_nonfinite=True)
            if scaler is None:
                optimizer.step()
            else:
                scaler.step(optimizer)
                scaler.update()
            cursor += len(group)
            global_step += 1
            if global_step == 1 and weights_digest(model) == initial_hash:
                raise RuntimeError("reasoning optimizer did not change native model weights")
            updates_since_checkpoint += 1
            epoch_examples += len(group)
            for index, value in enumerate(group_phase_sums):
                phase_sums[index] += value

            if updates_since_checkpoint >= options.checkpoint_every_updates:
                state = _payload(model, optimizer, scaler, options, tokenizer, manifest_sha256,
                                 epoch, cursor, order, global_step, history, best_dev, patience,
                                 phase_sums, epoch_examples, initial_hash, preflight)
                state.update({"sampler_rng": generator.get_state(), "cpu_rng": torch.get_rng_state(),
                              "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
                _atomic_torch_save(state, output / "latest.pt")
                updates_since_checkpoint = 0

        train_phase_losses = {
            key: phase_sums[index] / max(1, epoch_examples)
            for index, (key, _) in enumerate(PHASES)
        }
        development = _evaluate(model, dev_examples, device)
        entry = {"epoch": epoch, "global_step": global_step, "learning_rate": optimizer.param_groups[0]["lr"],
                 "train_phase_losses": train_phase_losses, "train_loss": sum(train_phase_losses.values()) / 6,
                 "development": development}
        history.append(entry)
        improved = development["loss"] < best_dev - options.early_stopping_min_delta
        if improved:
            best_dev = development["loss"]
            patience = 0
            best_state = _payload(model, optimizer, scaler, options, tokenizer, manifest_sha256,
                                  epoch, len(order), order, global_step, history, best_dev, patience,
                                  phase_sums, epoch_examples, initial_hash, preflight)
            best_state.update({"sampler_rng": generator.get_state(), "cpu_rng": torch.get_rng_state(),
                               "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
            _atomic_torch_save(best_state, output / "best.pt")
        else:
            patience += 1

        epoch += 1
        cursor, order = 0, []
        phase_sums, epoch_examples = [0.0] * len(PHASES), 0
        state = _payload(model, optimizer, scaler, options, tokenizer, manifest_sha256,
                         epoch, cursor, order, global_step, history, best_dev, patience,
                         phase_sums, epoch_examples, initial_hash, preflight)
        state.update({"sampler_rng": generator.get_state(), "cpu_rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
        latest_sha = _atomic_torch_save(state, output / "latest.pt")
        if patience >= options.early_stopping_patience:
            break

    report = {
        "status": "candidate_only",
        "best_checkpoint": str(output / "best.pt"),
        "latest_checkpoint": str(output / "latest.pt"),
        "latest_checkpoint_sha256": latest_sha,
        "epochs_completed": min(epoch - 1, options.epochs),
        "global_step": global_step,
        "best_development_loss": best_dev,
        "loss_history": history,
        "preflight": preflight,
        "heldout_test_used": False,
        "initial_weights_sha256": initial_hash,
    }
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
