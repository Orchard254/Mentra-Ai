"""Opt-in neural copy readout for Mentra V2 — additive, never changes default sampling.

A validated position-addressed readout can emit token IDs never trained as outputs by reading them
from the prompt by position (research/FROZEN_BASE_READOUT_RESULT.md, READOUT_ADAPTER_RESULT.md).
This module loads that readout as a separate adapter artifact and applies it ONLY to prompts that
carry an explicit COPY cue. With no cue, callers must use the unchanged `language.sample()`.

The readout is neural: it computes a learned attention over source-position embeddings and emits
the token at the selected position. The cue selects a pathway; it never supplies a hardcoded answer.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from .language import sample as default_sample
from ..tokenization.bpe import ByteBPE, SPECIALS

CUE = "COPY "
BOS, SEP, COPY_ID = SPECIALS["BOS"], SPECIALS["DOCSEP"], 500


class CopyReadout(nn.Module):
    """Position-addressed readout: keys are pure position embeddings (no token-content path);
    query is a learned step coordinate added to the SEP-position summary."""
    def __init__(self, d_model: int, length: int):
        super().__init__()
        self.length = length
        self.pos = nn.Embedding(length, d_model)
        self.step = nn.Embedding(length, d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)

    def read(self, summary: torch.Tensor) -> torch.Tensor:
        steps = torch.arange(self.length, device=summary.device)
        query = self.wq(summary.unsqueeze(1) + self.step(steps).unsqueeze(0))
        keys = self.wk(self.pos(steps)).unsqueeze(0).expand(query.shape[0], -1, -1)
        return torch.bmm(query, keys.transpose(1, 2)) / math.sqrt(summary.shape[-1])


def load_adapter(path: str | Path, d_model: int):
    """Load a verified readout artifact with weights_only=True and strict schema checks."""
    obj = torch.load(Path(path), map_location="cpu", weights_only=True)
    if obj.get("schema") != "mentra-readout-v1" or not isinstance(obj.get("tensors"), dict):
        raise ValueError("unsupported readout adapter schema")
    length = obj.get("length")
    if not isinstance(length, int) or length < 1:
        raise ValueError("invalid readout adapter length")
    readout = CopyReadout(d_model, length)
    expected = readout.state_dict()
    tensors = obj["tensors"]
    if tensors.keys() != expected.keys():
        raise ValueError("readout adapter tensor keys mismatch")
    for name, value in tensors.items():
        if (not isinstance(value, torch.Tensor) or value.shape != expected[name].shape
                or value.dtype != expected[name].dtype or not bool(torch.isfinite(value).all())):
            raise ValueError("readout adapter tensor mismatch: " + name)
    readout.load_state_dict(tensors, strict=True)
    readout.eval()
    readout.parent_weights_sha256 = obj.get("parent_weights_sha256")
    return readout, obj


@torch.no_grad()
def copy_with_readout(model, tokenizer: ByteBPE, prompt: str, readout: CopyReadout, *,
                      parent_weights_sha256: str | None = None, **sample_kwargs) -> dict:
    """If `prompt` starts with the exact CUE, emit the cued token sequence via the neural readout.
    Otherwise delegate to the unchanged default sampler. The adapter's parent weights SHA may be
    checked against the caller's expectation; a mismatch is a hard failure, never a silent fallback.
    """
    if not prompt.startswith(CUE):
        return default_sample(model, tokenizer, prompt, **sample_kwargs)
    if parent_weights_sha256 is not None:
        expected = getattr(readout, "parent_weights_sha256", None)
        if expected is not None and expected != parent_weights_sha256:
            raise ValueError("readout adapter parent weights mismatch")
    word = prompt[len(CUE):]
    if not word:
        raise ValueError("COPY cue requires a non-empty token sequence")
    token_ids = tokenizer.encode(word)
    length = readout.length
    if len(token_ids) != length:
        raise ValueError(f"cued sequence has {len(token_ids)} tokens; adapter requires {length}")
    seq = torch.tensor([[BOS, COPY_ID, *token_ids, SEP]], dtype=torch.long)
    x = model.embedding(seq)
    valid = seq != 0
    for block in model.blocks:
        x = block(x, valid)
    summary = model.norm(x)[:, -1, :]
    positions = readout.read(summary).argmax(-1)[0]
    emitted = [token_ids[int(positions[i])] for i in range(length)] + [SPECIALS["EOS"]]
    return {"prompt": prompt, "continuation": tokenizer.decode(emitted[:-1]),
            "token_ids": emitted, "terminated": True,
            "source": "neural position-addressed readout (opt-in COPY cue)"}
