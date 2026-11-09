"""V14 CPU research bridge into the real MentraLM PyTorch architecture.

The source is *learned by gradient descent in MentraLM* and subsequently frozen.
Target adapters never update its weights or earlier target adapters. These
properties ensure structural retention, NOT a new learned neural anti-forgetting
mechanism. Source predictions are treated as unverified experience, not truth.
No teacher truth enters adapter features or heldout selection.
"""
from __future__ import annotations
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F
from .model import MentraLM, ModelConfig

N_BITS = 6
STATES = tuple(range(1 << N_BITS))
TARGETS = ('source_xor_bit2', 'source_and_bit3', 'source_or_bit4')
CFG = ModelConfig(vocab_size=32, context_size=8, n_layers=1, n_heads=2, d_model=24, dropout=0.0)


def native_tokens(states: torch.Tensor) -> torch.Tensor:
    """Fixed 6-position binary observations, plus a final query token.

    Each observed bit has a distinct 2-token vocabulary slot. No answer or
    source label is encoded in these tokens.
    """
    if states.ndim != 1 or states.dtype != torch.long:
        raise ValueError('LONG_VECTOR_OF_STATES_REQUIRED')
    if bool(((states < 0) | (states >= 64)).any()):
        raise ValueError('STATE_OUT_OF_DOMAIN')
    cols = [2 + 2 * j + ((states >> j) & 1) for j in range(N_BITS)]
    cols.append(torch.full_like(states, 14))
    return torch.stack(cols, dim=-1)


def source_label(states: torch.Tensor) -> torch.Tensor:
    return ((states & 1) | ((states >> 1) & 1)).bitwise_and(1)


def target_label(states: torch.Tensor, name: str) -> torch.Tensor:
    c = source_label(states)
    if name == TARGETS[0]:
        return c ^ ((states >> 2) & 1)
    if name == TARGETS[1]:
        return c & ((states >> 3) & 1)
    if name == TARGETS[2]:
        return c | ((states >> 4) & 1)
    raise ValueError('UNKNOWN_TARGET')


def backbone_features(model: MentraLM, tokens: torch.Tensor) -> torch.Tensor:
    """The actual MentraLM embedding->blocks->normalization pathway."""
    if not isinstance(model, MentraLM):
        raise TypeError('NATIVE_MENTRALM_REQUIRED')
    if tokens.ndim != 2 or tokens.shape[1] > model.cfg.context_size:
        raise ValueError('INVALID_TOKENS')
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    x = model.token_embedding(tokens) + model.position_embedding(positions)[None]
    return model.final_norm(model.blocks(x))[:, -1, :]


@torch.no_grad()
def feature_bank(model: MentraLM, *, expose_concept: bool):
    model.eval()
    states = torch.arange(64, dtype=torch.long)
    tokens = native_tokens(states)
    hidden = backbone_features(model, tokens)
    logits, _ = model(tokens)
    c = (logits[:, -1, 1] - logits[:, -1, 0]).sigmoid().unsqueeze(1)
    if not expose_concept:
        c = torch.zeros_like(c) + .5
    raw = ((states[:, None] >> torch.arange(N_BITS)) & 1).to(torch.float32)
    return torch.cat((hidden, c, raw), dim=1).detach()


def task_features(bank: torch.Tensor, skill: str) -> torch.Tensor:
    """Explicit query/task identity; mandatory for a fair shared-head control."""
    if skill not in TARGETS:
        raise ValueError('UNKNOWN_TARGET')
    identity = torch.zeros((bank.shape[0], len(TARGETS)), dtype=bank.dtype, device=bank.device)
    identity[:, TARGETS.index(skill)] = 1
    return torch.cat((bank, identity), dim=-1)


class ConceptHead(nn.Module):
    def __init__(self, d_model: int = CFG.d_model + N_BITS + len(TARGETS)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model + 1, 16), nn.Tanh(), nn.Linear(16, 2))

    def forward(self, features):
        if features.ndim != 2 or features.shape[1] != self.net[0].in_features:
            raise ValueError('INVALID_FEATURE_DIMENSION')
        return self.net(features)


def digest_module(module: nn.Module) -> str:
    hashobj = sha256()
    for k, value in sorted(module.state_dict().items()):
        v = value.detach().cpu().contiguous()
        hashobj.update(k.encode())
        hashobj.update(str(v.dtype).encode())
        hashobj.update(str(tuple(v.shape)).encode())
        hashobj.update(v.numpy().tobytes())
    return hashobj.hexdigest()


def learn_source(model: MentraLM, train_states, *, steps=80, lr=0.003, batch=32, seed=0):
    if not isinstance(model, MentraLM):
        raise TypeError('NATIVE_MENTRALM_REQUIRED')
    if steps < 1 or lr <= 0 or batch < 1:
        raise ValueError('INVALID_TRAINING_CONFIG')
    rng = torch.Generator().manual_seed(seed)
    s = torch.tensor(tuple(train_states), dtype=torch.long)
    x = native_tokens(s)
    y = source_label(s)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        idx = torch.randint(len(s), (batch,), generator=rng)
        logits, _ = model(x[idx])
        loss = F.cross_entropy(logits[:, -1, :2], y[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return {'source_optimizer_steps': steps, 'source_example_presentations': steps * batch,
            'source_unique_labeled_states': len(s),
            'source_trainable_parameters': model.parameter_count(),
            'source_final_batch_loss': float(loss.item())}


@torch.no_grad()
def accuracy(head: ConceptHead, features: torch.Tensor, states, skill):
    idx = torch.tensor(tuple(states), dtype=torch.long)
    predicted = head(features[idx]).argmax(dim=-1)
    correct = int((predicted == target_label(idx, skill)).sum().item())
    return (correct, len(idx))


@torch.no_grad()
def source_accuracy(model: MentraLM, states):
    idx = torch.tensor(tuple(states), dtype=torch.long)
    logits, _ = model(native_tokens(idx))
    pred = logits[:, -1, :2].argmax(dim=-1)
    return (int((pred == source_label(idx)).sum().item()), len(idx))


def train_head(head: ConceptHead, features: torch.Tensor, states, skill: str,
               *, steps=100, batch=16, seed=0, lr=0.025):
    if skill not in TARGETS or steps < 1 or batch < 1 or lr <= 0:
        raise ValueError('INVALID_HEAD_TRAINING_CONFIG')
    rng = torch.Generator().manual_seed(seed)
    ids = torch.tensor(tuple(states), dtype=torch.long)
    x = features[ids]
    y = target_label(ids, skill)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
    head.train()
    for _ in range(steps):
        index = torch.randint(len(ids), (batch,), generator=rng)
        loss = F.cross_entropy(head(x[index]), y[index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    head.eval()
    return {'steps':steps,'label_presentations':steps*batch,'unique_labels':len(ids),
            'parameters_touched':sum(p.numel() for p in head.parameters()),
            'final_training_batch_loss':float(loss.item())}
