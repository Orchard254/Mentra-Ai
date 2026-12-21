"""T4 runtime, efficient-attention preflight and atomic reasoning checkpoint I/O."""
from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path

import torch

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


def _scheduled_learning_rate(step: int, total_steps: int, options) -> float:
    warmup = max(1, math.ceil(total_steps * options.warmup_fraction))
    if step <= warmup:
        return options.learning_rate * step / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return options.learning_rate * (options.final_lr_ratio + (1.0 - options.final_lr_ratio) * cosine)


