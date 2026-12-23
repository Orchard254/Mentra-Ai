"""Model-only V2 sampling: no teacher, grammar engine, or network calls."""
from __future__ import annotations

import math
from pathlib import Path

import torch

from ..artifacts.language import load, restore_model, tokenizer_from_state
from ..data.reasoning import PHASES
from ..modeling.language import LanguageModel
from ..tokenization.bpe import ByteBPE

from .readouts import (
    BIND_CUE as BIND_CUE,
    COPY_CUE as COPY_CUE,
    FIND_CUE as FIND_CUE,
    BindingReadout as BindingReadout,
    CopyReadout as CopyReadout,
    bind_with_readout as bind_with_readout,
    copy_with_readout as copy_with_readout,
    load_binding_readout as load_binding_readout,
    load_readout as load_readout,
    retrieve_and_copy as retrieve_and_copy,
    safe_passage_ids as safe_passage_ids,
)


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
def _decode(model: LanguageModel, tokenizer: ByteBPE, prompt: str, *, max_new_tokens: int = 40,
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
def _sample_raw(model: LanguageModel, tokenizer: ByteBPE, prompt: str, *, max_new_tokens: int = 40,
                seed: int = 42, temperature: float = 1.0, greedy: bool = True) -> dict:
    """Guarded raw sampler for checkpoints that have not been taught reasoning."""
    if getattr(model, "_mentra_reasoning_exposed", False):
        raise ValueError("raw decoding is blocked for reasoning-exposed checkpoints; use the Phase 6-only path")
    return _decode(
        model, tokenizer, prompt, max_new_tokens=max_new_tokens,
        seed=seed, temperature=temperature, greedy=greedy,
    )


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
    if not getattr(model, "_mentra_reasoning_exposed", False):
        raise ValueError("six-phase generation requires a reasoning-exposed checkpoint")
    normalized_question = question.strip()
    prefix = f"Question:\n{normalized_question}\n\n{PHASES[0][1]}:\n"
    prompt_length = 1 + len(tokenizer.encode(prefix))
    available = model.cfg.context_size - prompt_length
    if available < 1:
        raise ValueError("reasoning prompt leaves no generation context; final output withheld")
    budget = available if max_new_tokens is None else max_new_tokens
    if type(budget) is not int or not 1 <= budget <= available:
        raise ValueError("reasoning generation budget exceeds available context")
    raw = _decode(model, tokenizer, prefix, max_new_tokens=budget,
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
        model._mentra_reasoning_exposed = True
        result = sample_reasoning(model, tokenizer, prompt,
                                  max_new_tokens=max_new_tokens, **kwargs)
    else:
        result = _sample_raw(model, tokenizer, prompt,
                             max_new_tokens=40 if max_new_tokens is None else max_new_tokens,
                             **kwargs)
    return {**result, "weights_sha256": state["weights_sha256"],
            "profile": state["config"]["profile"]}


