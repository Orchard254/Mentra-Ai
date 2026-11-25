"""Research-only checkpoint loader for a different Python/serializer environment.

The accepted V2 lineage pins parent identity with BOTH a checkpoint file SHA-256 and a
weights digest computed from ``torch.save`` bytes. The latter is serializer-dependent and is
not reproducible across Python builds (verified: local 3.14.7 vs Colab 3.x). This helper keeps
the byte-level file SHA as the trust anchor and recomputes the serializer-dependent digest for
the current environment. It never writes to a checkpoint, never touches the ledger, and never
promotes anything. Use only for explicitly flagged research arms.
"""
from __future__ import annotations

from pathlib import Path

import torch

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import _validate_header, weights_digest
from mentra.modeling.language import LanguageModel


def load_portable(path: str | Path, expected_file_sha: str) -> dict:
    path = Path(path)
    actual = file_sha256(path)
    if actual != expected_file_sha:
        raise SystemExit(
            f'portable parent file SHA mismatch: {actual} != {expected_file_sha}'
        )
    state = torch.load(path, map_location='cpu', weights_only=True)
    cfg = _validate_header(state)              # schema, tokenizer, counters, protocol
    with torch.random.fork_rng(devices=[]):
        model = LanguageModel(cfg)
    model.load_state_dict(state['model'], strict=True)
    original = state['weights_sha256']
    state['weights_sha256'] = weights_digest(model)
    print(f'PORTABILITY weights digest {original[:16]} -> {state["weights_sha256"][:16]}',
          flush=True)
    return state
