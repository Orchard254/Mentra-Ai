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
            'tokenizer_sha256': tokenizer.sha256, 'source': 'unedited native V2 model output'}


def generate(checkpoint: str | Path, prompt: str, **kwargs) -> dict:
    state = load(checkpoint)
    model = restore_model(state)
    return {**sample(model, tokenizer_from_state(state), prompt, **kwargs),
            'weights_sha256': state['weights_sha256'], 'profile': state['config']['profile']}


@torch.no_grad()
def sample_many(model, tokenizer, prompts, *, max_new_tokens=16, batch_size=8):
    """Native greedy decoding in right-padded batches; no answer lookup or constrained labels."""
    if batch_size<1 or not 0<=max_new_tokens<=4096:raise ValueError('invalid generation budget')
    was_training=model.training;model.eval();result=[];device=next(model.parameters()).device
    try:
        for start in range(0,len(prompts),batch_size):
            group=prompts[start:start+batch_size]
            ids=[[1,*tokenizer.encode(p)] for p in group];generated=[[] for _ in group];done=[False]*len(group)
            for _ in range(max_new_tokens):
                contexts=[v[-model.cfg.context_size:] for v in ids];lengths=[len(v) for v in contexts];width=max(lengths)
                x=torch.tensor([v+[0]*(width-len(v)) for v in contexts],dtype=torch.long,device=device)
                logits=model(x)[0][torch.arange(len(group),device=device),torch.tensor(lengths,device=device)-1].clone()
                logits[:,[0,1,3]]=-torch.inf;logits[:,tokenizer.vocab_size:]=-torch.inf
                choices=logits.argmax(-1).tolist()
                for i,n in enumerate(choices):
                    if not done[i]:
                        ids[i].append(n);generated[i].append(n);done[i]=n==2
                if all(done):break
            result.extend({'prompt':p,'continuation':tokenizer.decode(g,errors='replace'),'token_ids':g,
                           'seed':42,'greedy':True,'temperature':1.,'max_new_tokens':max_new_tokens,
                           'terminated':bool(g and g[-1]==2),'tokenizer_sha256':tokenizer.sha256,
                           'source':'unedited native V2 model output; batched decoding'} for p,g in zip(group,generated))
    finally:model.train(was_training)
    return result
