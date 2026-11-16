"""Model-only V2 sampling: no teacher, grammar engine, or network calls."""
from __future__ import annotations

import math
from pathlib import Path

import torch

from ..artifacts.language import load, restore_model, tokenizer_from_state
from ..modeling.language import LanguageModel
from ..tokenization.bpe import ByteBPE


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
