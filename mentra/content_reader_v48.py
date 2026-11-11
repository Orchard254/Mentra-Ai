"""V48 development-only content-selected factor readouts for variable token layouts.

No teacher factor-state labels enter training. V46 action IDs and equivalence
bits provide graph pseudo-targets. Content-only and native-feature arms are
compared at matched graph labels, minibatches and optimizer step budgets.
This synthetic task still has stable special token identities and supplied
factor/action channels; success does NOT imply general language understanding.
"""
from __future__ import annotations

import math
import time

import torch
from torch import nn

from .native_factor_recovery_v47 import DEV_SEEDS
from .verifier_graph_v47 import infer_verifier_anchors, graph_anchor_loss


class ContentBagReader(nn.Module):
    """Learn factor evidence from token identities, not fixed factor positions.

    Deliberately no access to pretrained native model; honest scratch baseline.
    Token range and 8-token format are supplied, but factor-to-ID mapping is not.
    """
    def __init__(self, seed, transitions, feedback):
        super().__init__()
        _validate(seed, transitions, feedback)
        self.support = _support(transitions, feedback)
        torch.manual_seed(seed + 48001)
        self.values = nn.Embedding(32, 4)
        nn.init.normal_(self.values.weight, 0, 0.02)
        self.bias = nn.Parameter(torch.zeros(4))
        self.unlabeled_calibration_states = 0
        self.native_present = False

    def forward(self, x):
        _check_input(x, self.support)
        return (self.values(x[:, 1:7]).sum(dim=1) / math.sqrt(6) + self.bias).tanh()


class NativeContentAttentionReader(nn.Module):
    """Factor-specific soft token selection learned from *content* not position.

    Attention is conditioned on trainable token-ID keys, not factor-position
    indices. The actual values are the frozen Transformer token features;
    no direct raw token-to-output bypass. Compare pretrained vs scratch.
    """
    def __init__(self, source, seed, transitions, feedback):
        super().__init__()
        _validate(seed, transitions, feedback)
        self.support = _support(transitions, feedback)
        self.native = source.native
        for p in self.native.parameters():
            p.requires_grad_(False)
        train_rows = sorted({tuple(r) for t in transitions for r in t[:2]} |
                            {tuple(r) for f in feedback for r in f[:2]})
        n = self.native
        with torch.no_grad():
            n.eval()
            x = torch.tensor(train_rows, dtype=torch.long)
            feat = self._encode(x)[:, 1:7]
            self.register_buffer('mean', feat.reshape(-1, feat.shape[-1]).mean(0))
            self.register_buffer('scale', feat.reshape(-1, feat.shape[-1]).std(0, unbiased=False).clamp_min(.01))
        self.unlabeled_calibration_states = len(train_rows)
        self.native_present = True
        torch.manual_seed(seed + 48002)
        self.gates = nn.Embedding(32, 4)
        nn.init.zeros_(self.gates.weight)
        self.heads = nn.Parameter(torch.empty(4, n.cfg.d_model).normal_(0,.02))
        self.bias = nn.Parameter(torch.zeros(4))

    def _encode(self, x):
        n = self.native
        masked = x.clone()
        masked[:, -1] = 0
        return n.final_norm(n.blocks(n.token_embedding(masked) +
                             n.position_embedding(torch.arange(8, device=x.device))[None]))

    def forward(self, x):
        _check_input(x, self.support)
        self.native.eval()
        # Fine-tuning the native model is intentionally excluded; frozen source
        # comparisons cannot establish shared-weight continual learning.
        with torch.no_grad():
            feat = self._encode(x)[:, 1:7]
        z = (feat - self.mean) / self.scale
        logits = self.gates(x[:, 1:7]).transpose(1,2)
        attention = logits.softmax(-1)
        pooled = torch.einsum('bfp,bpd->bfd', attention, z)
        return ((pooled * self.heads[None]).sum(-1) / math.sqrt(z.shape[-1]) + self.bias).tanh()


def _support(transitions, feedback):
    pool = frozenset(int(v) for t in transitions for r in t[:3] for v in r)
    if any(int(v) not in pool for f in feedback for r in f[:2] for v in r):
        raise ValueError('VERIFIER_VOCAB_OUTSIDE_ACTION_POOL')
    return pool


def _validate(seed, transitions, feedback):
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValueError('DEVELOPMENT_SEEDS_ONLY')
    if len(transitions) != 512 or len(feedback) != 512:
        raise ValueError('V46_ACTION_AND_VERIFIER_BUDGET_REQUIRED')
    for b,a,c,j in transitions:
        if tuple(b)!=tuple(c) or type(j) is not int or j not in range(4):
            raise ValueError('INVALID_ACTION_DATA')


def _check_input(x, support):
    if not isinstance(x, torch.Tensor) or x.dtype!=torch.long or x.ndim!=2 or x.shape[1]!=8:
        raise ValueError('EXPECTED_EIGHT_TOKEN_IDS')
    if any(int(v) not in support for v in x.flatten()):
        raise ValueError('UNSUPPORTED_TOKEN')


def train_content(model, transitions, feedback, seed, *, steps=50):
    """Use graph-only pseudo labels; charge every optimizer step/forward pass."""
    _validate(seed, transitions, feedback)
    if type(steps) is not int or steps not in (5,10,20,50,100,200):
        raise ValueError('UNREGISTERED_STEP_BUDGET')
    anchors = infer_verifier_anchors(transitions, feedback)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.012, weight_decay=0)
    start = time.process_time()
    for step in range(steps):
        loss = graph_anchor_loss(model, anchors, batch_size=64, seed=seed*1009 + step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return {
        'optimizer_steps': steps,
        'pseudo_anchor_presentations': 4*steps*64,
        'graph_actions':len(transitions),'graph_verifier_bits':len(feedback),
        'graph_rows_used':[x.verified_component_size for x in anchors],
        'unlabeled_calibration_states':model.unlabeled_calibration_states,
        'trainable_params':sum(p.numel() for p in params),
        'native_present':model.native_present,
        'factor_truth_labels_used':0,
        'process_cpu_seconds':time.process_time()-start,
    }
