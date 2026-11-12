"""Independent native Mentra checkpoint inference; no teacher or network calls."""
from __future__ import annotations

import torch

from ..artifacts.checkpoints import load_checkpoint, model_from_checkpoint
from ..tokenization.byte import ByteTokenizer


@torch.no_grad()
def generate(checkpoint_path: str, prompt: str, *, max_new_tokens: int = 80,
             temperature: float = 1.0, greedy: bool = True, device: str = "cpu", seed: int = 42) -> str:
    if not prompt or not max_new_tokens >= 0 or temperature <= 0:
        raise ValueError("prompt must be nonempty, new tokens nonnegative and temperature positive")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but is unavailable")
    loc = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device)
    state = load_checkpoint(checkpoint_path, map_location="cpu")
    model = model_from_checkpoint(state, loc)
    tokenizer = ByteTokenizer()
    tokens = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=loc)
    if not 1 <= tokens.shape[1] <= model.cfg.context_size:
        raise ValueError("prompt must fit trained model context window")
    generator = torch.Generator(device=loc)
    generator.manual_seed(seed)
    for _ in range(max_new_tokens):
        logits, _ = model(tokens[:, -model.cfg.context_size:])
        next_scores = logits[:, -1, :]
        if greedy:
            next_token = next_scores.argmax(dim=-1, keepdim=True)
        else:
            distribution = torch.softmax(next_scores / temperature, dim=-1)
            next_token = torch.multinomial(distribution, num_samples=1, generator=generator)
        tokens = torch.cat((tokens, next_token), dim=1)
    return tokenizer.decode(tokens[0].tolist())
