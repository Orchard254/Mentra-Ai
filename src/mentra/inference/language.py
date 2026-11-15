"""Model-only V2 sampling: no teacher, grammar engine, or network calls."""
from __future__ import annotations

import math
from pathlib import Path

import torch

from ..artifacts.language import load, restore_model, tokenizer_from_state
from ..modeling.language import LanguageModel
from ..tokenization.bpe import ByteBPE


@torch.no_grad()
def sample(model: LanguageModel, tokenizer: ByteBPE, prompt: str, *, max_new_tokens: int = 40,
           seed: int = 42, temperature: float = 1.0, greedy: bool = True) -> dict:
    if not 0 <= max_new_tokens <= 4096 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('invalid sampling budget/temperature')
    ids = [1, *tokenizer.encode(prompt)]
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    generated = []
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            tokens = torch.tensor([ids[-model.cfg.context_size:]], dtype=torch.long, device=device)
            logits = model(tokens)[0][0, -1].clone()
            logits[[0, 1, 3]] = -torch.inf
            logits[tokenizer.vocab_size:] = -torch.inf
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
            'tokenizer_sha256': tokenizer.sha256, 'source': 'unedited native V2 model output', 'device': str(device)}


def generate(checkpoint: str | Path, prompt: str, *, device: str = 'cpu', **kwargs) -> dict:
    state = load(checkpoint)
    model = restore_model(state, device=device)
    return {**sample(model, tokenizer_from_state(state), prompt, **kwargs),
            'weights_sha256': state['weights_sha256'], 'profile': state['config']['profile']}
