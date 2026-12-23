"""Opt-in inference readouts for explicitly cued copy and binding probes."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from ..artifacts.language import weights_digest
from ..modeling.language import LanguageModel
from ..tokenization.bpe import ByteBPE, SPECIALS


def _raw_sample(model, tokenizer: ByteBPE, prompt: str, **kwargs) -> dict:
    """Defer the shared sampler import to avoid an inference-module cycle."""
    from .language import _sample_raw

    return _sample_raw(model, tokenizer, prompt, **kwargs)


def _require_non_reasoning_checkpoint(model) -> None:
    if getattr(model, "_mentra_reasoning_exposed", False):
        raise ValueError("specialized readouts are disabled for reasoning-exposed checkpoints; use generate()")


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
    _require_non_reasoning_checkpoint(model)
    if not prompt.startswith(COPY_CUE):
        return _raw_sample(model, tokenizer, prompt, **sample_kwargs)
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


# --- Content-based retrieval + readout (opt-in) ---
# Verified in research/SPAN_LOCATION_CONTROLLED_RESULT.md and COMBINED_VARLEN_RESULT.md.
# Uses the SAME frozen base embeddings; no new model parameters beyond the readout adapter.
FIND_CUE = 'FIND '
_IN_SEP = ' IN: '


def safe_passage_ids(tokenizer: ByteBPE, text: str) -> list[int]:
    """Tokenize a whitespace-separated passage into IDs that PRESERVE each word's own BPE span.

    Whole-text BPE encoding merges across word boundaries (verified), which destroys the contiguous
    token sequence of an individual word and breaks span retrieval. Encoding each word separately
    and joining with the space token ID keeps word spans intact. Contract: whitespace-separated
    units; punctuation attached to a word is part of that word's encoding.
    """
    space = tokenizer.encode(' ')[0]
    ids: list[int] = []
    for i, word in enumerate(text.split()):
        if i:
            ids.append(space)
        ids.extend(tokenizer.encode(word))
    return ids


def _select_span(model, token_ids: list[int], query_ids: list[int]) -> tuple[int, list[int]]:
    """Locate a query token sequence in an unmarked passage by mean cosine over the frozen
    base's normalized token embeddings. Returns (start_index, span_token_ids)."""
    L = len(query_ids)
    if L < 1 or L > len(token_ids):
        raise ValueError('query length invalid for passage')
    emb = model.embedding.weight.detach()
    emb = emb / torch.linalg.vector_norm(emb, dim=1, keepdim=True).clamp_min(1e-12)
    q = emb[torch.tensor(query_ids)]
    scores = []
    for start in range(0, len(token_ids) - L + 1):
        window = emb[torch.tensor(token_ids[start:start + L])]
        scores.append(float((window * q).sum(dim=1).mean()))
    best = max(range(len(scores)), key=lambda i: scores[i])
    return best, token_ids[best:best + L]


@torch.no_grad()
def retrieve_and_copy(model, tokenizer: ByteBPE, prompt: str, readout: CopyReadout, *,
                      passage_ids: list[int] | None = None,
                      parent_weights_sha256: str | None = None, **sample_kwargs) -> dict:
    """Opt-in: `FIND <word> IN: <passage>` locates the word by content in the unmarked passage via
    full-sequence cosine over frozen token embeddings, then emits its token IDs with the verified
    position-addressed readout. If `passage_ids` is omitted, the passage text is tokenized by
    `safe_passage_ids` (per-word encoding) so BPE merges across word boundaries cannot destroy a
    word's token span. Without the exact cue, delegates to the unchanged sampler.
    """
    _require_non_reasoning_checkpoint(model)
    if not prompt.startswith(FIND_CUE) or _IN_SEP not in prompt:
        return _raw_sample(model, tokenizer, prompt, **sample_kwargs)
    expected = getattr(readout, 'parent_weights_sha256', None)
    if not isinstance(expected, str):
        raise ValueError('readout adapter missing parent weights digest')
    if parent_weights_sha256 is not None and expected != parent_weights_sha256:
        raise ValueError('readout adapter parent weights mismatch')
    if weights_digest(model) != expected:
        raise ValueError('readout adapter parent weights mismatch with actual model')
    body = prompt[len(FIND_CUE):]
    query_text, passage_text = body.split(_IN_SEP, 1)
    if not query_text:
        raise ValueError('FIND cue requires a query')
    if passage_ids is None:
        if not passage_text:
            raise ValueError('FIND cue requires a passage')
        passage_ids = safe_passage_ids(tokenizer, passage_text)
    query_ids = tokenizer.encode(query_text)
    start, span = _select_span(model, passage_ids, query_ids)
    if len(span) > readout.length:
        raise ValueError('located span longer than readout adapter length')
    # feed selected token IDs directly to the readout (no text roundtrip)
    seq = torch.tensor([[SPECIALS['BOS'], _COPY_ID, *span, SPECIALS['DOCSEP']]], dtype=torch.long)
    x = model.embedding(seq)
    for block in model.blocks:
        x = block(x, seq != 0)
    summary = model.norm(x)[:, -1, :]
    pos = readout.read(summary).argmax(-1)[0]
    emitted = [span[int(pos[i])] for i in range(len(span))] + [SPECIALS['EOS']]
    return {'prompt': prompt, 'continuation': tokenizer.decode(emitted[:-1]),
            'token_ids': emitted, 'terminated': True, 'span_start': start,
            'source': 'neural content retrieval + position readout (opt-in FIND cue)'}


# --- Subject-conditioned binding readout (opt-in; frozen base, additive) ---
# Pre-registered in research/ADDITIVE_BINDING_READOUT_DESIGN.md. The cue only selects
# the pathway; the yes/no decision is produced by learned adapter weights, never a rule.
BIND_CUE = 'BIND '
_BIND_ID = 501


class BindingReadout(nn.Module):
    """Learned pointer from a queried subject's frozen state to its chain's group state.

    Keys/values come from frozen passage hidden states; the query is the frozen hidden
    state at the subject in the question. Nothing in the base checkpoint is modified.
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, 2, bias=False)

    def read(self, subject_state: torch.Tensor, passage_states: torch.Tensor,
             valid: torch.Tensor | None = None) -> torch.Tensor:
        q = self.wq(subject_state).unsqueeze(1)
        keys = self.wk(passage_states)
        logits = torch.bmm(q, keys.transpose(1, 2)) / math.sqrt(subject_state.shape[-1])
        if valid is not None:
            logits = logits.masked_fill(~valid.unsqueeze(1), -torch.inf)
        context = torch.bmm(torch.softmax(logits, dim=-1), self.wv(passage_states)).squeeze(1)
        return self.out(context)


def load_binding_readout(path: str | Path, *, model: LanguageModel, tokenizer: ByteBPE):
    """Strict, weights_only loader for a binding adapter; parent and tokenizer digests mandatory."""
    obj = torch.load(Path(path), map_location='cpu', weights_only=True)
    if obj.get('schema') != 'mentra-binding-v1' or not isinstance(obj.get('tensors'), dict):
        raise ValueError('unsupported binding adapter schema')
    parent_sha, tokenizer_sha = obj.get('parent_weights_sha256'), obj.get('tokenizer_sha256')
    import re as _re
    if not isinstance(parent_sha, str) or not _re.fullmatch('[0-9a-f]{64}', parent_sha):
        raise ValueError('binding adapter missing parent weights digest')
    if not isinstance(tokenizer_sha, str) or not _re.fullmatch('[0-9a-f]{64}', tokenizer_sha):
        raise ValueError('binding adapter missing tokenizer digest')
    if weights_digest(model) != parent_sha:
        raise ValueError('binding adapter parent weights mismatch with actual model')
    if tokenizer.sha256 != tokenizer_sha:
        raise ValueError('binding adapter tokenizer mismatch with actual tokenizer')
    readout = BindingReadout(model.cfg.d_model)
    expected = readout.state_dict()
    tensors = obj['tensors']
    if tensors.keys() != expected.keys():
        raise ValueError('binding adapter tensor keys mismatch')
    for name, value in tensors.items():
        if (not isinstance(value, torch.Tensor) or value.shape != expected[name].shape
                or value.dtype != expected[name].dtype or not bool(torch.isfinite(value).all())):
            raise ValueError('binding adapter tensor mismatch: ' + name)
    readout.load_state_dict(tensors, strict=True)
    readout.eval()
    readout.parent_weights_sha256 = parent_sha
    return readout, obj


@torch.no_grad()
def bind_with_readout(model, tokenizer: ByteBPE, prompt: str, readout: BindingReadout, *,
                      parent_weights_sha256: str | None = None, **sample_kwargs) -> dict:
    """Opt-in: `BIND Is <subject> in the <group> group? IN: <passage>` selects the
    subject-conditioned neural readout. Without the exact cue, delegates to sample()."""
    _require_non_reasoning_checkpoint(model)
    if not prompt.startswith(BIND_CUE) or ' IN: ' not in prompt:
        return _raw_sample(model, tokenizer, prompt, **sample_kwargs)
    expected = getattr(readout, 'parent_weights_sha256', None)
    if not isinstance(expected, str):
        raise ValueError('binding adapter missing parent weights digest')
    if parent_weights_sha256 is not None and expected != parent_weights_sha256:
        raise ValueError('binding adapter parent weights mismatch')
    if weights_digest(model) != expected:
        raise ValueError('binding adapter parent weights mismatch with actual model')
    question, passage_text = prompt[len(BIND_CUE):].split(' IN: ', 1)
    words = question.split()
    if len(words) < 4 or words[0].lower() != 'is':
        raise ValueError('BIND cue requires an Is-subject-in-group question')
    subject_text = words[1]
    q_ids, p_ids = tokenizer.encode(question), safe_passage_ids(tokenizer, passage_text)
    sub_start, _ = _select_span(model, q_ids, tokenizer.encode(subject_text))
    subject_pos = sub_start + len(tokenizer.encode(subject_text)) - 1
    sep = SPECIALS['DOCSEP']
    seq = torch.tensor([[SPECIALS['BOS'], _BIND_ID, *q_ids, sep, *p_ids, sep]], dtype=torch.long)
    x = model.embedding(seq)
    for block in model.blocks:
        x = block(x, seq != 0)
    x = model.norm(x)[0]
    q_start = 2 + subject_pos
    passage_states = x[2 + len(q_ids) + 1:2 + len(q_ids) + 1 + len(p_ids)]
    if passage_states.shape[0] == 0:
        raise ValueError('BIND cue requires a non-empty passage')
    logits = readout.read(x[q_start].unsqueeze(0), passage_states.unsqueeze(0))[0]
    choice = int(logits.argmax())
    answer = tokenizer.encode(('yes.' if choice == 0 else 'no.'))
    emitted = [*answer, SPECIALS['EOS']]
    return {'prompt': prompt, 'continuation': tokenizer.decode(answer),
            'token_ids': emitted, 'terminated': True,
            'source': 'neural subject-conditioned binding readout (opt-in BIND cue)'}
