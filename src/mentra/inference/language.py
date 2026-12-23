"""Model-only V2 sampling: no teacher, grammar engine, or network calls."""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from ..artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from ..data.reasoning import PHASES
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
def _sample_raw(model: LanguageModel, tokenizer: ByteBPE, prompt: str, *, max_new_tokens: int = 40,
           seed: int = 42, temperature: float = 1.0, greedy: bool = True) -> dict:
    if type(max_new_tokens) is not int or not 0 <= max_new_tokens <= 8192 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('invalid sampling budget/temperature')
    ids = [1, *tokenizer.encode(prompt)]
    parameters = getattr(model, "parameters", None)
    try:
        device = next(parameters()).device if callable(parameters) else torch.device("cpu")
    except StopIteration:
        device = torch.device("cpu")
    rng = torch.Generator(device=device).manual_seed(seed)
    generated = []
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            tokens = torch.tensor([ids[-model.cfg.context_size:]], dtype=torch.long, device=device)
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(tokens)[0][0, -1].clone()
            else:
                logits = model(tokens)[0][0, -1].clone()
            logits[[0, 1, 3]] = -torch.inf
            logits[tokenizer.vocab_size:] = -torch.inf
            if not generated:
                # An immediate EOS produces an empty answer and hides prompt-alignment failures.
                logits[2] = -torch.inf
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


@torch.no_grad()
def sample(model: LanguageModel, tokenizer: ByteBPE, prompt: str, *, max_new_tokens: int = 40,
           seed: int = 42, temperature: float = 1.0, greedy: bool = True) -> dict:
    """Backward-compatible sampler for checkpoints not exposed to reasoning."""
    return _sample_raw(
        model, tokenizer, prompt, max_new_tokens=max_new_tokens,
        seed=seed, temperature=temperature, greedy=greedy,
    )


def render_final_output(trajectory: str) -> str:
    """Extract Phase 6 only from a complete, correctly ordered six-phase trajectory."""
    import re

    if not isinstance(trajectory, str) or not trajectory.strip():
        raise ValueError("incomplete six-phase trajectory; final output withheld")
    labels = [label for _, label in PHASES]
    alternatives = "|".join(re.escape(label) for label in labels)
    pattern = re.compile(r"^(" + alternatives + r"):[ \t]*$", re.MULTILINE)
    headings = list(pattern.finditer(trajectory))
    if [match.group(1) for match in headings] != labels:
        raise ValueError("malformed six-phase trajectory; final output withheld")
    bodies = []
    for index, match in enumerate(headings):
        start = match.end()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(trajectory)
        body = trajectory[start:end].strip()
        if not body:
            raise ValueError("empty reasoning phase; final output withheld")
        bodies.append(body)
    return bodies[-1]


@torch.no_grad()
def sample_reasoning(model: LanguageModel, tokenizer: ByteBPE, question: str, *,
                     max_new_tokens: int | None = None, seed: int = 42,
                     temperature: float = 1.0, greedy: bool = True) -> dict:
    """Generate the six-phase trajectory internally and return only Phase 6."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("reasoning question must be non-empty")
    normalized_question = question.strip()
    prefix = f"Question:\n{normalized_question}\n\n{PHASES[0][1]}:\n"
    prompt_length = 1 + len(tokenizer.encode(prefix))
    available = model.cfg.context_size - prompt_length
    if available < 1:
        raise ValueError("reasoning prompt leaves no generation context; final output withheld")
    budget = available if max_new_tokens is None else max_new_tokens
    if type(budget) is not int or not 1 <= budget <= available:
        raise ValueError("reasoning generation budget exceeds available context")
    raw = _sample_raw(model, tokenizer, prefix, max_new_tokens=budget,
                      seed=seed, temperature=temperature, greedy=greedy)
    if not raw["terminated"]:
        raise ValueError("six-phase trajectory did not terminate; final output withheld")
    trajectory = f"{PHASES[0][1]}:\n{raw['continuation']}"
    final_output = render_final_output(trajectory)
    return {
        "prompt": normalized_question, "continuation": final_output,
        "final_output": final_output, "seed": seed, "greedy": greedy,
        "temperature": temperature, "max_new_tokens": budget, "terminated": True,
        "tokenizer_sha256": tokenizer.sha256,
        "source": "native V2 six-phase generation; Phase 6 only",
    }


def generate(checkpoint: str | Path, prompt: str, **kwargs) -> dict:
    state = load(checkpoint)
    model = restore_model(state)
    tokenizer = tokenizer_from_state(state)
    max_new_tokens = kwargs.pop("max_new_tokens", None)
    exposure = state.get("curriculum_exposure", state.get("protocol", {}).get("stages", ()))
    if "reasoning" in exposure:
        result = sample_reasoning(model, tokenizer, prompt,
                                  max_new_tokens=max_new_tokens, **kwargs)
    else:
        result = _sample_raw(model, tokenizer, prompt,
                             max_new_tokens=40 if max_new_tokens is None else max_new_tokens,
                             **kwargs)
    return {**result, "weights_sha256": state["weights_sha256"],
            "profile": state["config"]["profile"]}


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
        return _sample_raw(model, tokenizer, prompt, **sample_kwargs)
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
    if not prompt.startswith(FIND_CUE) or _IN_SEP not in prompt:
        return _sample_raw(model, tokenizer, prompt, **sample_kwargs)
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
    if not prompt.startswith(BIND_CUE) or ' IN: ' not in prompt:
        return _sample_raw(model, tokenizer, prompt, **sample_kwargs)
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
