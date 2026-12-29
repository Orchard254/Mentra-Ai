"""Shared native V2 runtime primitives for the one student training engine."""
from __future__ import annotations

import time

import torch

from ..modeling.language import LanguageConfig, LanguageModel


def make_grad_scaler(enabled: bool):
    """Use the current AMP API when available and support older PyTorch."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    """Move AdamW moment tensors to the parameter device after checkpoint restore."""
    for state in optimizer.state.values():
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = state.get(key)
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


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
    """Verify a complete FP16 forward/backward/optimizer update on an NVIDIA T4."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; the canonical student requires a T4 for 8,192-token lessons")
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
    cfg = config or LanguageConfig.student()
    if cfg.context_size != context_size:
        raise ValueError("preflight config must match the full requested context")
    started = time.perf_counter()
    model = LanguageModel(cfg).to(device)
    model.gradient_checkpointing = True
    model.train()
    tokens = torch.randint(4, cfg.vocab_size, (1, context_size), device=device, dtype=torch.long)
    targets = torch.roll(tokens, shifts=-1, dims=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    scaler = make_grad_scaler(enabled=True)
    optimizer.zero_grad(set_to_none=True)
    parameter_before = model.embedding.weight.detach().clone()
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            _, loss = model(tokens, targets)
        if loss is None or not bool(torch.isfinite(loss)):
            raise RuntimeError("T4 preflight produced a non-finite loss")
        scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if (not gradients or any(not bool(torch.isfinite(gradient).all()) for gradient in gradients)
            or not any(bool(torch.count_nonzero(gradient)) for gradient in gradients)):
        raise RuntimeError("T4 preflight produced missing, zero or non-finite gradients")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize()
    if scaler.get_scale() < scale_before or torch.equal(parameter_before, model.embedding.weight):
        raise RuntimeError("T4 preflight optimizer update was skipped or did not change weights")
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    total_memory = torch.cuda.get_device_properties(0).total_memory
    if peak_reserved > int(total_memory * 0.95):
        raise RuntimeError("T4 preflight consumed more than 95% of device memory")
    report = {
        "gpu": name, "compute_capability": list(capability), "context_size": context_size,
        "attention_backend": "pytorch_sdpa_efficient_attention",
        "dtype": "fp16_autocast_with_fp32_master_weights", "gradient_checkpointing": True,
        "gradient_scaling": "enabled", "gradient_scale": scaler.get_scale(),
        "loss": float(loss.detach()), "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved, "device_total_bytes": total_memory,
        "optimizer_update_verified": True, "elapsed_seconds": time.perf_counter() - started,
        "status": "passed",
    }
    del optimizer, scaler, model, tokens, targets, gradients, loss, parameter_before
    torch.cuda.empty_cache()
    return report


def learning_rate(step: int, options) -> float:
    """Cosine schedule shared by initial and recovered lesson runs."""
    import math

    warmup = max(1, math.ceil(options.total_steps * options.warmup_fraction))
    if step <= warmup:
        return options.learning_rate * step / warmup
    progress = (step - warmup) / max(1, options.total_steps - warmup)
    return options.learning_rate * (
        options.final_lr_ratio + (1 - options.final_lr_ratio) * .5 * (1 + math.cos(math.pi * progress))
    )


def engine_fingerprint() -> str:
    """Bind exact recovery to all code that can change training state or objectives."""
    import hashlib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(str(torch.__version__).encode())
    files = (
        "training/language.py", "training/runtime.py", "training/continuation.py", "training/objectives.py",
        "artifacts/language.py", "curriculum/planner.py", "data/documents.py", "data/reasoning.py", "data/reasoning_schema.py",
        "modeling/language.py", "tokenization/bpe.py", "inference/language.py", "evaluation/language.py",
        "evaluation/diagnosis.py", "evaluation/learning_control.py", "evaluation/reasoning.py",
    )
    for name in files:
        digest.update((root / name).read_bytes())
    return digest.hexdigest()
