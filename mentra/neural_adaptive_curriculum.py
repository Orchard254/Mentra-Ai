"""V16: rehearsal-free adaptive skill training with capped neural-head capacity.

Uses a native trained-and-frozen MentraLM feature bank from V14/V15. Research
methods share the same 626 parameter SharedHead tensor layout. A separate
4-skill/five-skill gate in the study measures whether all old skills survive.
This is synthetic neural retention research, not general semantic learning.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import torch
from torch import nn
from torch.nn import functional as F
from .shared_neural_retention import SKILLS, SharedHead, Consolidation, labels, task_bank

ARMS = ('naive_shared', 'consolidated_shared', 'gradient_mask', 'fixed_partition', 'random_backbone_partition')
BATCH = 16
CAP_STEPS = 160
CHECK_EVERY = 10
MASTERY_STREAK = 2


def _validate_parts(train, validation):
    a, b = tuple(train), tuple(validation)
    if not a or not b or any(type(v) is not int or v not in range(64) for v in a + b):
        raise ValueError('INVALID_PARTITIONS')
    if len(set(a)) != len(a) or len(set(b)) != len(b) or set(a) & set(b):
        raise ValueError('PARTITION_OVERLAP')
    return a, b


def _flat_params(model: SharedHead):
    return tuple(model.parameters())


class GradientMask:
    """Capped importance-based *gradient masking*, not true orthogonal OGD.

    After each current skill, average squared margin gradients from its own
    acquisition examples. Protect the most sensitive fixed fraction of all
    parameters when learning later skills. Persist cumulative importance and
    a Boolean protection mask (two head-size arrays). No old examples replayed.
    """
    def __init__(self, protected_fraction: float = .20):
        if type(protected_fraction) is not float or not 0 < protected_fraction < 1:
            raise ValueError('INVALID_PROTECTION_FRACTION')
        self.fraction = protected_fraction
        self.importance = None
        self.mask = None
        self.probed_examples = 0
        self.completed_skills = 0

    def post_backward(self, model: SharedHead):
        if self.mask is not None:
            for p, mask in zip(_flat_params(model), self.mask):
                if p.grad is not None:
                    p.grad.masked_fill_(mask, 0)

    def learn_protected_parameters(self, model: SharedHead, bank, states, skill):
        ids = tuple(states)
        if any(type(v) is not int or v not in range(64) for v in ids) or len(set(ids)) != len(ids):
            raise ValueError('INVALID_IMPORTANCE_STATES')
        if not ids:
            raise ValueError('EMPTY_IMPORTANCE_STATES')
        params = _flat_params(model)
        scores = [torch.zeros_like(p) for p in params]
        inputs = task_bank(bank, skill)
        model.eval()
        for state in ids:
            logits = model(inputs[state:state+1])
            margin = logits[0, 1] - logits[0, 0]
            grads = torch.autograd.grad(margin, params)
            for total, g in zip(scores, grads):
                total.add_(g.detach().square() / len(ids))
        if self.importance is not None:
            scores = [old + new for old, new in zip(self.importance, scores)]
        self.importance = tuple(x.detach() for x in scores)
        scores_flat = torch.cat([x.reshape(-1) for x in self.importance])
        k = max(1, int(scores_flat.numel() * self.fraction))
        # Stable tied-score deterministic order is essential for replay.
        order = torch.argsort(scores_flat, descending=True, stable=True)
        combined = torch.zeros_like(scores_flat, dtype=torch.bool)
        combined[order[:k]] = True
        sizes = [p.numel() for p in params]
        self.mask = tuple(x.reshape(p.shape) for x, p in zip(combined.split(sizes), params))
        self.completed_skills += 1
        self.probed_examples += len(ids)

    def retained_scalars(self):
        return 0 if self.importance is None else 2*sum(p.numel() for p in self.importance)


class PartitionedHead(nn.Module):
    """Same SharedHead 626-parameter tensors, fixed disjoint hidden units.

    The common output bias is never used/updated; task i uses its own preassigned
    3-4 hidden neurons. Parameters never grow, but later skills have less
    effective capacity. It is *not* shared-representation continual learning.
    """
    def __init__(self, width=16):
        super().__init__()
        self.net = SharedHead(width=width).net
        groups = torch.arange(width) % len(SKILLS)
        self.register_buffer('assignment', groups)

    def forward(self, x, skill):
        if skill not in SKILLS:
            raise ValueError('UNKNOWN_SKILL')
        if x.ndim != 2 or x.shape[1] != self.net[0].in_features:
            raise ValueError('BAD_FEATURE_SHAPE')
        x = torch.tanh(self.net[0](x))
        mask = (self.assignment == SKILLS.index(skill)).to(dtype=x.dtype, device=x.device)
        # Do not use shared bias: no cross-task effect from training it.
        return F.linear(x * mask, self.net[2].weight, bias=None)

    def trained_parameter_count(self):
        return sum(p.numel() for p in self.net.parameters())


@torch.no_grad()
def accuracy(model, bank, states, skill):
    ids = torch.tensor(tuple(states), dtype=torch.long)
    x = task_bank(bank, skill)[ids]
    logits = model(x, skill) if isinstance(model, PartitionedHead) else model(x)
    return int((logits.argmax(-1) == labels(ids, skill)).sum().item()), len(ids)


def train_stage(model, bank, train, validation, skill, *, arm, seed,
                cap=CAP_STEPS, batch=BATCH, check_every=CHECK_EVERY,
                consolidation=None, gradient_mask=None):
    if skill not in SKILLS or arm not in ARMS or type(seed) is not int or type(cap) is not int or cap < 1 or type(batch) is not int or batch < 1:
        raise ValueError('INVALID_TRAIN_CONFIGURATION')
    if type(check_every) is not int or not 1 <= check_every <= cap:
        raise ValueError('INVALID_CHECK_CADENCE')
    if (arm == 'consolidated_shared') != (consolidation is not None):
        raise ValueError('CONSOLIDATION_MISMATCH')
    if (arm == 'gradient_mask') != (gradient_mask is not None):
        raise ValueError('PROTECTION_MISMATCH')
    if isinstance(model, PartitionedHead) != (arm in ('fixed_partition', 'random_backbone_partition')):
        raise ValueError('MODEL_ARM_MISMATCH')
    train, validation = _validate_parts(train, validation)
    train_ids = torch.tensor(train, dtype=torch.long)
    x = task_bank(bank, skill)[train_ids]
    y = labels(train_ids, skill)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.025, weight_decay=0.0)
    # Training and validation are strictly separate; no evaluation/test feedback.
    consecutive = 0
    attained = False
    checkpoints=[]
    start = time.perf_counter()
    for step in range(1, cap+1):
        model.train()
        idx = torch.randint(len(train), (batch,), generator=gen)
        logits = model(x[idx], skill) if isinstance(model, PartitionedHead) else model(x[idx])
        loss = F.cross_entropy(logits, y[idx])
        if consolidation is not None:
            loss = loss + consolidation.penalty(model)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if gradient_mask is not None:
            gradient_mask.post_backward(model)
        if isinstance(model, PartitionedHead):
            # Shared output bias receives no gradients; exclude weight decay below.
            model.net[2].bias.grad = None
        opt.step()
        if step % check_every == 0 or step == cap:
            model.eval()
            t=accuracy(model,bank,train,skill)
            v=accuracy(model,bank,validation,skill)
            clean = t[0]==t[1] and v[0]==v[1]
            consecutive = consecutive + 1 if clean else 0
            checkpoints.append({'step':step,'train_correct':t[0], 'train_total':t[1],
                                'validation_correct':v[0],'validation_total':v[1],
                                'mastery_streak':consecutive})
            if consecutive >= MASTERY_STREAK:
                attained=True
                break
    elapsed = time.perf_counter()-start
    if consolidation is not None:
        consolidation.consolidate(model, task_bank(bank, skill), train)
    if gradient_mask is not None:
        gradient_mask.learn_protected_parameters(model, bank, train, skill)
    return {'skill':skill,'arm':arm,'optimizer_steps':step,'supervised_presentations':step*batch,
            'unique_training_states':len(train),'unique_validation_states':len(validation),
            'mastered_train_validation':attained,'train_validation_checkpoints':checkpoints,
            'elapsed_train_seconds':elapsed,
            'trainable_parameter_slots':sum(p.numel() for p in model.parameters()),
            'extra_importance_probes':len(train) if arm in ('consolidated_shared','gradient_mask') else 0}
