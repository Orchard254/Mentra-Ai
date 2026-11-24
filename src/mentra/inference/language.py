"""Model-only V2 sampling: no teacher, grammar engine, or network calls."""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from ..artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from ..modeling.language import LanguageModel
from ..tokenization.bpe import ByteBPE, SPECIALS


def _utf8_continuation_needed(tokenizer: ByteBPE, generated: list[int]) -> bool:
    """True when a raw UTF-8 continuation byte is the only valid next byte token.

    Byte BPE keeps raw 0x80-0xBF tokens for multilingual fallback. Emitting one
    without a preceding lead byte produces an invalid standalone byte, which a
    small model can otherwise select under greedy argmax. Merge tokens carry
    their own complete byte sequences and are unaffected.
    """
    raw = bytearray()
    for token_id in generated:
        if 0 <= token_id < len(tokenizer.vocabulary):
            raw.extend(tokenizer.vocabulary[token_id])
    index = len(raw) - 1
    continuation = 0
    while index >= 0 and 0x80 <= raw[index] <= 0xBF:
        continuation += 1
        index -= 1
    if index < 0:
        return False
    lead = raw[index]
    if 0xC2 <= lead <= 0xDF:
        expected = 1
    elif 0xE0 <= lead <= 0xEF:
        expected = 2
    elif 0xF0 <= lead <= 0xF4:
        expected = 3
    else:
        return False
    return continuation < expected


@torch.no_grad()
def sample(model: LanguageModel, tokenizer: ByteBPE, prompt: str, *, max_new_tokens: int = 40,
           seed: int = 42, temperature: float = 1.0, greedy: bool = True) -> dict:
    if not 0 <= max_new_tokens <= 4096 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('invalid sampling budget/temperature')
    ids = [1, *tokenizer.encode(prompt)]
    rng = torch.Generator().manual_seed(seed)
    generated = []
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            tokens = torch.tensor([ids[-model.cfg.context_size:]], dtype=torch.long)
            logits = model(tokens)[0][0, -1].clone()
            logits[[0, 1, 3]] = -torch.inf
            logits[tokenizer.vocab_size:] = -torch.inf
            if not _utf8_continuation_needed(tokenizer, generated):
                # Raw UTF-8 continuation bytes are invalid as a first byte.
                continuation_ids = [4 + byte for byte in range(0x80, 0xC0)]
                logits[continuation_ids] = -torch.inf
            next_id = int(logits.argmax()) if greedy else int(torch.multinomial(
                torch.softmax(logits / temperature, dim=-1), 1, generator=rng))
            generated.append(next_id)
            ids.append(next_id)
            if next_id == 2:
                break
    finally:
        model.train(was_training)
    return {'prompt': prompt, 'continuation': tokenizer.decode(generated, errors='replace'),
            'token_ids': generated, 'seed': seed, 'greedy': greedy, 'temperature': temperature,
            'max_new_tokens': max_new_tokens, 'terminated': bool(generated and generated[-1] == 2),
            'tokenizer_sha256': tokenizer.sha256, 'source': 'unedited native V2 model output'}


def generate(checkpoint: str | Path, prompt: str, **kwargs) -> dict:
    state = load(checkpoint)
    model = restore_model(state)
    return {**sample(model, tokenizer_from_state(state), prompt, **kwargs),
            'weights_sha256': state['weights_sha256'], 'profile': state['config']['profile']}


# --- Opt-in neural copy readout (additive; default sample() above is unchanged) ---
# Validated in research/FROZEN_BASE_READOUT_RESULT.md and READOUT_ADAPTER_RESULT.md.
COPY_CUE = 'COPY '
_COPY_ID = 500


class CopyReadout(nn.Module):
    """Position-addressed readout: keys are pure position embeddings (no token-content path),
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


def load_readout(path: str | Path, *, model: LanguageModel, tokenizer: ByteBPE):
    """Load a verified readout adapter with weights_only=True and STRICT compatibility checks.

    The adapter's parent weights digest and tokenizer digest are mandatory and are verified against
    the ACTUAL model and tokenizer supplied. A missing or mismatched hash is a hard failure — there
    is no silent fallback. This addresses review finding 2 (conditional compatibility checks).
    """
    obj = torch.load(Path(path), map_location='cpu', weights_only=True)
    if obj.get('schema') != 'mentra-readout-v1' or not isinstance(obj.get('tensors'), dict):
        raise ValueError('unsupported readout adapter schema')
    length = obj.get('length')
    if not isinstance(length, int) or length < 1:
        raise ValueError('invalid readout adapter length')
    parent_sha = obj.get('parent_weights_sha256')
    tokenizer_sha = obj.get('tokenizer_sha256')
    import re as _re
    if not isinstance(parent_sha, str) or not _re.fullmatch('[0-9a-f]{64}', parent_sha):
        raise ValueError('readout adapter missing parent weights digest')
    if not isinstance(tokenizer_sha, str) or not _re.fullmatch('[0-9a-f]{64}', tokenizer_sha):
        raise ValueError('readout adapter missing tokenizer digest')
    if weights_digest(model) != parent_sha:
        raise ValueError('readout adapter parent weights mismatch with actual model')
    if tokenizer.sha256 != tokenizer_sha:
        raise ValueError('readout adapter tokenizer mismatch with actual tokenizer')
    readout = CopyReadout(model.cfg.d_model, length)
    expected = readout.state_dict()
    tensors = obj['tensors']
    if tensors.keys() != expected.keys():
        raise ValueError('readout adapter tensor keys mismatch')
    for name, value in tensors.items():
        if (not isinstance(value, torch.Tensor) or value.shape != expected[name].shape
                or value.dtype != expected[name].dtype or not bool(torch.isfinite(value).all())):
            raise ValueError('readout adapter tensor mismatch: ' + name)
    readout.load_state_dict(tensors, strict=True)
    readout.eval()
    readout.parent_weights_sha256 = parent_sha
    return readout, obj


@torch.no_grad()
def copy_with_readout(model, tokenizer: ByteBPE, prompt: str, readout: CopyReadout, *,
                      parent_weights_sha256: str | None = None, **sample_kwargs) -> dict:
    """Marked-source copy ONLY: emit the token sequence written after an exact `COPY ` cue.

    This does NOT search an unmarked passage — locating a requested span is an unsolved research
    problem (research/SPAN_SELECTION_RESULT.md). With no COPY cue it delegates to the unchanged
    default sampler. The cue selects a neural pathway; it never supplies a hardcoded answer.
    """
    if not prompt.startswith(COPY_CUE):
        return sample(model, tokenizer, prompt, **sample_kwargs)
    expected = getattr(readout, 'parent_weights_sha256', None)
    if not isinstance(expected, str):
        raise ValueError('readout adapter missing parent weights digest')
    if parent_weights_sha256 is not None and expected != parent_weights_sha256:
        raise ValueError('readout adapter parent weights mismatch')
    if weights_digest(model) != expected:
        raise ValueError('readout adapter parent weights mismatch with actual model')
    word = prompt[len(COPY_CUE):]
    if not word:
        raise ValueError('COPY cue requires a non-empty token sequence')
    token_ids = tokenizer.encode(word)
    length = readout.length
    if len(token_ids) != length:
        raise ValueError(f'cued sequence has {len(token_ids)} tokens; adapter requires {length}')
    seq = torch.tensor([[SPECIALS['BOS'], _COPY_ID, *token_ids, SPECIALS['DOCSEP']]], dtype=torch.long)
    x = model.embedding(seq)
    for block in model.blocks:
        x = block(x, seq != 0)
    summary = model.norm(x)[:, -1, :]
    positions = readout.read(summary).argmax(-1)[0]
    emitted = [token_ids[int(positions[i])] for i in range(length)] + [SPECIALS['EOS']]
    return {'prompt': prompt, 'continuation': tokenizer.decode(emitted[:-1]),
            'token_ids': emitted, 'terminated': True,
            'source': 'neural position-addressed readout (opt-in COPY cue)'}
