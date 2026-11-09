"""V15: rehearsal-free shared neural skill heads on native MentraLM features.

No prior examples or labels are replayed when training later tasks. The optional
consolidation penalty uses per-parameter sensitivity statistics computed while
that task was being learned, not a saved input buffer. This is an experimental
mechanism, not a guarantee of forgetting prevention or semantic understanding.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import torch
from torch import nn
from torch.nn import functional as F
from .neural_concept_bridge import N_BITS, feature_bank, source_label

SKILLS = ('xor_bit2', 'and_bit3', 'or_bit4', 'xor_bit5', 'and_bit2')
FAMILIES = ('XOR', 'AND', 'OR', 'XOR', 'AND')
BASE_DIM = 24 + 1 + N_BITS  # frozen native backbone, concept probability, six raw bits


def labels(states: torch.Tensor, skill: str) -> torch.Tensor:
    if skill not in SKILLS:
        raise ValueError('UNKNOWN_SKILL')
    if states.ndim != 1 or states.dtype != torch.long or bool(((states < 0) | (states >= 64)).any()):
        raise ValueError('INVALID_STATES')
    c = source_label(states)
    operations = {'xor_bit2': c ^ ((states >> 2) & 1),
                  'and_bit3': c & ((states >> 3) & 1),
                  'or_bit4': c | ((states >> 4) & 1),
                  'xor_bit5': c ^ ((states >> 5) & 1),
                  'and_bit2': c & ((states >> 2) & 1)}
    return operations[skill]


def task_bank(bank: torch.Tensor, skill: str) -> torch.Tensor:
    if skill not in SKILLS or bank.ndim != 2 or bank.shape != (64, BASE_DIM):
        raise ValueError('INVALID_TASK_FEATURES')
    tid = torch.zeros((64, len(SKILLS)), dtype=bank.dtype, device=bank.device)
    tid[:, SKILLS.index(skill)] = 1.0
    return torch.cat((bank, tid), dim=-1)


class SharedHead(nn.Module):
    def __init__(self, width: int = 16):
        super().__init__()
        if type(width) is not int or width < 2:
            raise ValueError('BAD_WIDTH')
        self.net = nn.Sequential(nn.Linear(BASE_DIM + len(SKILLS), width),
                                 nn.Tanh(), nn.Linear(width, 2))

    def forward(self, x: torch.Tensor):
        if x.ndim != 2 or x.shape[1] != BASE_DIM + len(SKILLS):
            raise ValueError('BAD_FEATURE_SHAPE')
        return self.net(x)


class Consolidation:
    """Online diagonal sensitivity regularizer, kept without rehearsal rows.

    Each task contributes squared per-sample gradient of the output logit
    margin at its own acquisition time. Importance is normalized to an average
    of 1 per parameter; a decayed sum and the current parameter anchor are the
    only retained metadata. This is a heuristic, not a true Bayesian Fisher.
    """
    def __init__(self, strength: float = 0.05, decay: float = 1.0):
        if not 0 <= strength <= 100 or not 0 <= decay <= 1:
            raise ValueError('INVALID_CONSOLIDATION_CONFIG')
        self.strength = strength
        self.decay = decay
        self.importance = None
        self.anchor = None
        self.skills_consolidated = 0
        self.sensitivity_forward_calls = 0

    def penalty(self, model: SharedHead):
        if self.importance is None:
            return torch.zeros((), dtype=next(model.parameters()).dtype)
        return .5 * self.strength * sum((i * (p - base).square()).sum()
                                            for p, i, base in zip(model.parameters(), self.importance, self.anchor))

    def consolidate(self, model: SharedHead, features: torch.Tensor, states):
        if not isinstance(model, SharedHead):
            raise TypeError('EXPECTED_SHARED_HEAD')
        ids = tuple(states)
        if not ids or any(type(v) is not int or v not in range(64) for v in ids):
            raise ValueError('INVALID_ACQUISITION_STATES')
        params = tuple(model.parameters())
        importance = [torch.zeros_like(p) for p in params]
        model.eval()
        for state in ids:
            logits = model(features[state:state+1])
            margin = logits[0, 1] - logits[0, 0]
            grad = torch.autograd.grad(margin, params)
            for out, g in zip(importance, grad):
                out.add_(g.detach().square() / len(ids))
        norm = sum(t.sum().item() for t in importance) / sum(p.numel() for p in params)
        # Normalizing avoids an accidental zero-penalty task if the current
        # classifier is confident; note this may over-restrict later learning.
        importance = [i / max(norm, 1e-10) for i in importance]
        if self.importance is not None:
            importance = [self.decay * old + new
                          for old, new in zip(self.importance, importance)]
        self.importance = tuple(i.detach().clone() for i in importance)
        self.anchor = tuple(p.detach().clone() for p in params)
        self.skills_consolidated += 1
        self.sensitivity_forward_calls += len(ids)

    def retained_scalars(self):
        return 0 if self.importance is None else sum(x.numel() for x in self.importance) * 2


@torch.no_grad()
def evaluate(model: SharedHead, bank: torch.Tensor, states, skill: str):
    states = tuple(states)
    idx = torch.tensor(states, dtype=torch.long)
    prediction = model(task_bank(bank, skill)[idx]).argmax(dim=-1)
    return int((prediction == labels(idx, skill)).sum().item()), len(states)


def learn_skill(model: SharedHead, bank: torch.Tensor, states, skill: str, *,
                steps: int, seed: int, batch: int = 16, lr: float = .025,
                consolidation: Consolidation | None = None):
    if skill not in SKILLS or type(steps) is not int or steps < 1 or type(batch) is not int or batch < 1 or lr <= 0:
        raise ValueError('INVALID_TRAIN_CONFIG')
    ids = torch.tensor(tuple(states), dtype=torch.long)
    if not len(ids) or len(set(ids.tolist())) != len(ids):
        raise ValueError('BAD_TRAIN_STATES')
    rng = torch.Generator().manual_seed(seed)
    x = task_bank(bank, skill)[ids]
    y = labels(ids, skill)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    last = None
    for _ in range(steps):
        draw = torch.randint(len(ids), (batch,), generator=rng)
        ce = F.cross_entropy(model(x[draw]), y[draw])
        total = ce + (consolidation.penalty(model) if consolidation else 0)
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        last = float(ce.item())
    model.eval()
    if consolidation is not None:
        consolidation.consolidate(model, task_bank(bank, skill), tuple(ids.tolist()))
    return {'optimizer_steps':steps, 'supervised_presentations':steps*batch,
            'unique_training_states':len(ids), 'last_batch_ce':last,
            'trainable_params':sum(p.numel() for p in model.parameters())}


def snapshot_hash(module: nn.Module):
    h=sha256()
    for key, tensor in sorted(module.state_dict().items()):
        h.update(key.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
