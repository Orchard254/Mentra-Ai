"""Portable zero-cost native model validation for development agents."""
from __future__ import annotations

from dataclasses import asdict
import sys

import torch

from ..modeling.transformer import MentraLM, ModelConfig
from ..tokenization.byte import ByteTokenizer


def run_doctor() -> dict:
    cfg = ModelConfig(context_size=16, d_model=16, n_heads=4, n_layers=1)
    torch.manual_seed(1)
    model = MentraLM(cfg)
    tokens = torch.tensor([[ord(ch) for ch in "hello, world"]], dtype=torch.long)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    _, loss = model(tokens, tokens)
    before = model.token_embedding.weight.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    moved = not torch.equal(before, model.token_embedding.weight.detach())
    if not moved or not torch.isfinite(loss):
        raise RuntimeError("native model failed neural optimizer smoke")
    expected = ByteTokenizer().decode(ByteTokenizer().encode("Mentra ✓"))
    if expected != "Mentra ✓":
        raise RuntimeError("byte tokenizer round trip failed")
    return {"status": "pass", "torch": torch.__version__, "python": sys.version.split()[0],
            "cuda_available": torch.cuda.is_available(), "test_model": asdict(cfg),
            "test_parameters": model.parameter_count(), "real_gradient_update": moved,
            "scope": "runtime-only; no historical checkpoints, accuracy or transfer claim"}
