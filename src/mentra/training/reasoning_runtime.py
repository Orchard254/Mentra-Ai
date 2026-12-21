"""T4 runtime, efficient-attention preflight and atomic reasoning checkpoint I/O."""
from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from ..data.reasoning import PHASES

from ..modeling.language import LanguageConfig, LanguageModel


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
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="mentra-reasoning-", suffix=".pt", delete=False) as handle:
            temporary = Path(handle.name)
        torch.save(_cpu_tree(payload), temporary)
        with temporary.open("rb+") as handle:
            handle.flush()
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
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("schema") != "mentra-reasoning-training-v1":
        raise ValueError("unsupported reasoning checkpoint schema")
    return state


def _scheduled_learning_rate(step: int, total_steps: int, options) -> float:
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


def preflight_t4(*, context_size: int = 8192, config: LanguageConfig | None = None) -> dict:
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
    cfg = config or LanguageConfig.reasoning()
    if cfg.context_size != context_size:
        raise ValueError("preflight config must match the full requested context")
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


