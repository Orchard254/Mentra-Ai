"""Explicit split loading and deterministic input provenance for initial native LM training.

This is a text-corpus validator, not a semantic near-duplicate detector. A serious
model release needs a separate contamination audit for large external corpora.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch

from ..tokenization.byte import ByteTokenizer


@dataclass(frozen=True)
class Corpus:
    train: torch.Tensor
    val: torch.Tensor
    train_sha256: str
    val_sha256: str
    train_bytes: int
    val_bytes: int


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_corpus(train_file: str | Path, val_file: str | Path, context_size: int) -> Corpus:
    """Require explicit, separate, non-identical train/val files; no implicit auto-split."""
    train_path, val_path = Path(train_file).resolve(), Path(val_file).resolve()
    if train_path == val_path:
        raise ValueError("train and validation paths must be different")
    train, val = train_path.read_bytes(), val_path.read_bytes()
    if len(train) <= context_size or len(val) <= context_size:
        raise ValueError("both datasets must exceed context_size in bytes")
    if sha256_bytes(train) == sha256_bytes(val):
        raise ValueError("train and validation file contents are identical")
    # Detect exact shared substantive *lines*, not superficial punctuation or whitespace.
    def signature_lines(content: bytes) -> set[bytes]:
        return {line.strip() for line in content.splitlines() if len(line.strip()) >= 12}
    collision = signature_lines(train) & signature_lines(val)
    if collision:
        raise ValueError("exact content leakage: substantive lines occur in both splits")
    # ByteTokenizer uses UTF-8 and explicitly rejects invalid UTF-8 source input.
    tok = ByteTokenizer()
    return Corpus(
        train=torch.tensor(tok.encode(train.decode("utf-8")), dtype=torch.long),
        val=torch.tensor(tok.encode(val.decode("utf-8")), dtype=torch.long),
        train_sha256=sha256_bytes(train), val_sha256=sha256_bytes(val),
        train_bytes=len(train), val_bytes=len(val),
    )


def sample_batch(data: torch.Tensor, *, batch_size: int, context: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if batch_size < 1 or len(data) <= context:
        raise ValueError("invalid batch size or insufficient tokens")
    starts = torch.randint(0, len(data) - context, (batch_size,))
    offsets = torch.arange(context)
    return (
        data[starts[:, None] + offsets].to(device),
        data[starts[:, None] + offsets + 1].to(device),
    )
