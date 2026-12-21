"""T4-first, full-trajectory supervised training for Mentra Dataset 01."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..artifacts.language import weights_digest
from ..data.reasoning import PHASES, encode_trajectory
from ..modeling.language import LanguageConfig, LanguageModel
from ..tokenization.bpe import ByteBPE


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    # AdamW keeps its scalar step counter on CPU when capturable=False; only
    # moment tensors belong beside the CUDA parameters.
    for state in optimizer.state.values():
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = state.get(key)
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def _atomic_torch_save(payload: dict, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".mentra-reasoning-", delete=False) as handle:
            temporary = Path(handle.name)
        torch.save(_cpu_tree(payload), temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    digest = _sha256(path)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    sidecar_tmp = sidecar.with_suffix(sidecar.suffix + ".tmp")
    sidecar_tmp.write_text(digest + "\n", encoding="ascii")
    os.replace(sidecar_tmp, sidecar)
    return digest


def _load_checkpoint(path: Path) -> dict:
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not path.is_file() or not sidecar.is_file():
        raise ValueError("reasoning checkpoint or integrity sidecar is missing")
    if _sha256(path) != sidecar.read_text(encoding="ascii").strip():
        raise ValueError("reasoning checkpoint SHA-256 mismatch")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or state.get("schema") != "mentra-reasoning-training-v1":
        raise ValueError("unsupported reasoning checkpoint schema")
    return state


def _scheduled_learning_rate(step: int, total_steps: int, options: ReasoningOptions) -> float:
    warmup = max(1, math.ceil(total_steps * options.warmup_fraction))
    if step <= warmup:
        return options.learning_rate * step / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return options.learning_rate * (options.final_lr_ratio + (1.0 - options.final_lr_ratio) * cosine)


def _phase_loss(logits: torch.Tensor, targets: torch.Tensor, phase_ids: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
    values = []
    for phase_index, (_, label) in enumerate(PHASES):
        mask = phase_ids == phase_index
        if not bool(mask.any()):
            raise ValueError(f"trajectory has no target tokens for {label}")
        values.append(F.cross_entropy(logits[mask].float(), targets[mask], reduction="mean"))
    return torch.stack(values).mean(), [float(value.detach()) for value in values]


def _autocast(device: torch.device):
    return torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" else torch.autocast(
        device_type="cpu", enabled=False
    )


def _attention_context(device: torch.device):
    if device.type != "cuda":
        from contextlib import nullcontext
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)


def preflight_t4(*, context_size: int = 8192) -> dict:
    """Prove a full-context FP16 forward/backward pass on the actual Colab T4."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; canonical reasoning training requires a T4")
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    if "T4" not in name.upper() or capability != (7, 5):
        raise RuntimeError(f"expected NVIDIA T4 (compute capability 7.5), found {name} {capability}")
    if context_size != 8192:
        raise ValueError("canonical T4 preflight must exercise the full 8,192-token context")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda:0")
    cfg = LanguageConfig.reasoning()
    model = LanguageModel(cfg).to(device)
    model.gradient_checkpointing = True
    model.train()
    tokens = torch.randint(4, cfg.vocab_size, (1, context_size), device=device, dtype=torch.long)
    targets = torch.roll(tokens, shifts=-1, dims=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    optimizer.zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            _, loss = model(tokens, targets)
        if loss is None or not bool(torch.isfinite(loss)):
            raise RuntimeError("T4 preflight produced a non-finite loss")
        loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if not gradients or any(not bool(torch.isfinite(gradient).all()) for gradient in gradients):
        raise RuntimeError("T4 preflight produced missing or non-finite gradients")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize()
    report = {
        "gpu": name,
        "compute_capability": list(capability),
        "context_size": context_size,
        "attention_backend": "pytorch_sdpa_efficient_attention",
        "dtype": "fp16_autocast_with_fp32_master_weights",
        "gradient_checkpointing": True,
        "loss": float(loss.detach()),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "status": "passed",
    }
    del optimizer, model, tokens, targets, gradients, loss
    torch.cuda.empty_cache()
    return report


def _evaluate(model: LanguageModel, examples, device: torch.device) -> dict:
    model.eval()
    sums = [0.0] * len(PHASES)
    counts = [0] * len(PHASES)
    with torch.no_grad():
        for example in examples:
            x = torch.tensor(example.input_ids, dtype=torch.long, device=device).unsqueeze(0)
            y = torch.tensor(example.target_ids, dtype=torch.long, device=device)
            phase_ids = torch.tensor(example.phase_ids, dtype=torch.long, device=device)
            with _attention_context(device):
                with _autocast(device):
                    logits, _ = model(x)
            for phase_index, (_, label) in enumerate(PHASES):
                mask = phase_ids == phase_index
                if not bool(mask.any()):
                    raise ValueError(f"validation trajectory lacks {label}")
                value = F.cross_entropy(logits[0, mask].float(), y[mask], reduction="mean")
                sums[phase_index] += float(value)
                counts[phase_index] += 1
    phase_losses = {key: sums[index] / counts[index] for index, (key, _) in enumerate(PHASES)}
    return {"loss": sum(phase_losses.values()) / len(PHASES), "phase_losses": phase_losses,
            "examples": len(examples)}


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
