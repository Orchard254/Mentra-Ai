"""Versioned native model checkpoints with atomic writes and safe loading."""
from __future__ import annotations

import hashlib
from dataclasses import asdict
import os
from pathlib import Path
import tempfile

import torch

from ..modeling.transformer import MentraLM, ModelConfig

SCHEMA = "mentra-native-v1"
TOKENIZER = "utf8-bytes-v1"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_torch_save(data: dict, path: str | Path) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, prefix=".mentra-", suffix=".pt", delete=False) as handle:
            name = handle.name
            torch.save(data, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, target)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)
    return file_sha256(target)


def load_checkpoint(path: str | Path, *, map_location: str | torch.device = "cpu") -> dict:
    """No arbitrary pickle execution; only explicit supported schema can be resumed."""
    obj = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(obj, dict) or obj.get("schema") != SCHEMA or obj.get("tokenizer") != TOKENIZER:
        raise ValueError("unsupported Mentra checkpoint schema or tokenizer")
    required = {"config", "model", "optimizer", "step", "data", "training", "cpu_rng_state", "best_val_loss"}
    if not required <= obj.keys():
        raise ValueError("checkpoint lacks required training/provenance state")
    ModelConfig(**obj["config"])
    if not isinstance(obj["step"], int) or obj["step"] < 0:
        raise ValueError("invalid checkpoint step")
    return obj


def model_from_checkpoint(checkpoint: dict, device: torch.device) -> MentraLM:
    cfg = ModelConfig(**checkpoint["config"])
    model = MentraLM(cfg).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model


def training_state(*, model: MentraLM, optimizer: torch.optim.Optimizer, step: int,
                   data: dict, training: dict, best_val_loss: float) -> dict:
    return {"schema": SCHEMA, "tokenizer": TOKENIZER, "config": asdict(model.cfg),
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "step": step, "data": data, "training": training,
            "cpu_rng_state": torch.get_rng_state(), "best_val_loss": best_val_loss,
            # GPU RNG state is a list of tensors, still valid weights_only data.
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
