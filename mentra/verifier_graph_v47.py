"""V47 development-only: signed-verifier graph anchors for native factor learning.

Does NOT see teacher factor states, heldout evaluation rows, or native model answers.
Inputs are V46's existing 512 action-labelled triplets and 512 Boolean
same/different feedback pairs. Each graph component has unknown global sign.
The largest verified connected component per factor is used as an anchor;
unidentified components are NEVER silently treated as ground truth.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from typing import Sequence
import hashlib
import json

TokenRow = tuple[int, ...]


@dataclass(frozen=True)
class GraphAnchor:
    channel: int
    anchors: tuple[tuple[TokenRow, int], ...]
    verified_component_size: int
    component_count: int
    observed_vertices: int
    observed_edges: int
    refused_vertices: int
    anchor_sha256: str


class ContradictoryFeedback(ValueError):
    pass


class UnidentifiableGraph(ValueError):
    pass


def _row(raw) -> TokenRow:
    if isinstance(raw, (str, bytes)):
        raise ValueError('BAD_TOKENS')
    try:
        row = tuple(int(k) for k in raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('BAD_TOKENS') from exc
    if len(row) != 8 or any(k < 0 or k >= 32 for k in row):
        raise ValueError('INVALID_TOKEN_ROW')
    return row


class ParityUnionFind:
    """Parity p(u)^p(v) inferred from signed edges; refuse contradictions."""
    def __init__(self):
        self.parent = {}
        self.parity = {}
        self.size = {}
        self.edges = 0

    def _add(self, x):
        if x not in self.parent:
            self.parent[x] = x
            self.parity[x] = 0
            self.size[x] = 1

    def find(self, x):
        self._add(x)
        if self.parent[x] == x:
            return x, 0
        root, shift = self.find(self.parent[x])
        self.parity[x] ^= shift
        self.parent[x] = root
        return root, self.parity[x]

    def connect(self, u, v, xor):
        if xor not in (0, 1) or type(xor) is not int:
            raise ValueError('BAD_PARITY')
        ru, pu = self.find(u)
        rv, pv = self.find(v)
        self.edges += 1
        if ru == rv:
            if (pu ^ pv) != xor:
                raise ContradictoryFeedback('INCONSISTENT_VERIFIER_GRAPH')
            return
        # Deterministic union makes repeated graph construction reproducible.
        if self.size[ru] < self.size[rv] or (self.size[ru] == self.size[rv] and ru > rv):
            ru, rv, pu, pv = rv, ru, pv, pu
        self.parent[rv] = ru
        self.parity[rv] = pu ^ pv ^ xor
        self.size[ru] += self.size[rv]


def infer_verifier_anchors(transitions, feedback, *, min_anchor_size=8) -> tuple[GraphAnchor, ...]:
    """Infer orientation targets without pointwise state labels.

    V46 action identity means the named channel flips, all other channels
    remain equal. Feedback provides ONLY an equality bit for a named channel.
    For every channel choose the largest connected component. Its arbitrary
    global orientation is acceptable for diagnostic factor recovery up to sign.
    Other components cannot be oriented against it without extra evidence.
    """
    if type(min_anchor_size) is not int or min_anchor_size < 2:
        raise ValueError('BAD_COMPONENT_THRESHOLD')
    if not transitions or not feedback:
        raise ValueError('EMPTY_GRAPH_INPUT')
    graph = [ParityUnionFind() for _ in range(4)]
    for rec in transitions:
        if len(rec) != 4 or type(rec[3]) is not int or rec[3] not in range(4):
            raise ValueError('BAD_ACTION_RECORD')
        before, after, twice = (_row(rec[k]) for k in (0, 1, 2))
        if twice != before:
            raise ValueError('BROKEN_ACTION_INVOLUTION')
        action = rec[3]
        for j in range(4):
            graph[j].connect(before, after, int(action == j))
    for rec in feedback:
        if len(rec) != 4 or type(rec[2]) is not int or rec[2] not in range(4) or type(rec[3]) is not int or rec[3] not in (0, 1):
            raise ValueError('BAD_EQUIVALENCE_RECORD')
        left, right = _row(rec[0]), _row(rec[1])
        j, same = rec[2], rec[3]
        graph[j].connect(left, right, 1 - same)
    result = []
    for j, g in enumerate(graph):
        groups = defaultdict(list)
        for token in sorted(g.parent):
            root, parity = g.find(token)
            groups[root].append((token, parity))
        if not groups:
            raise UnidentifiableGraph('NO_CONNECTED_FACTOR_STATES')
        # Canonical tie-break: largest, then lexicographically first token.
        ranked = sorted(groups.values(), key=lambda comp: (-len(comp), min(x for x, _ in comp)))
        dominant = ranked[0]
        if len(dominant) < min_anchor_size:
            raise UnidentifiableGraph('INSUFFICIENT_CONNECTED_FACTOR_STATES')
        canonical_origin = min((k for k, _ in dominant))
        origin_parity = dict(dominant)[canonical_origin]
        anchored = tuple(sorted((token, parity ^ origin_parity) for token, parity in dominant))
        serialized = json.dumps(anchored, separators=(',', ':')).encode('utf-8')
        result.append(GraphAnchor(
            channel=j, anchors=anchored, verified_component_size=len(anchored),
            component_count=len(ranked), observed_vertices=len(g.parent),
            observed_edges=g.edges, refused_vertices=len(g.parent) - len(anchored),
            anchor_sha256=hashlib.sha256(serialized).hexdigest(),
        ))
    return tuple(result)


def anchor_coverage(anchors, rows) -> tuple[dict, ...]:
    """Coverage of rows known from input only, without any factor-state labels."""
    keys = [_row(row) for row in rows]
    answer = []
    for a in anchors:
        given = dict(a.anchors)
        covered = sum(key in given for key in keys)
        answer.append({'factor':a.channel, 'covered_rows':covered,
                       'row_total':len(keys),'row_coverage':covered / max(1,len(keys)),
                       'components':a.component_count, 'largest_component':a.verified_component_size})
    return tuple(answer)


def graph_anchor_loss(model, anchors, *, batch_size=64, seed=0, steepness=4.0):
    """Direct first-order signal at output zero, no provided factor-state bits.

    Uses pseudo-orientations inferred solely from parity graph. Up to four
    additional encoder passes per optimizer step are charged by caller.
    """
    import torch
    import torch.nn.functional as F
    if type(seed) is not int or type(batch_size) is not int or batch_size < 1:
        raise ValueError('BAD_ANCHOR_BATCH')
    if not 0 < steepness <= 100:
        raise ValueError('BAD_ANCHOR_STEEPNESS')
    generator = torch.Generator().manual_seed(seed)
    losses = []
    for anchor in anchors:
        if not anchor.anchors:
            raise UnidentifiableGraph('EMPTY_FACTOR_ANCHOR')
        ix = torch.randint(len(anchor.anchors), (batch_size,), generator=generator)
        rows = torch.tensor([anchor.anchors[k][0] for k in ix.tolist()], dtype=torch.long)
        signs = torch.tensor([2 * anchor.anchors[k][1] - 1 for k in ix.tolist()], dtype=torch.float32)
        outputs = model(rows)[:, anchor.channel]
        losses.append(F.softplus(-steepness * signs * outputs).mean())
    return torch.stack(losses).mean()


def fit_v46_graph_anchored(model, transitions, feedback, seed, *, steps=300, weight=0.35, batch=64):
    """Drop-in V46 dev arm with same teacher pools and optimizer steps.

    This is a different objective/extra forward work; measure its cost.
    Leaves the native base frozen, as V46 does; no old-task example replay.
    Must run on exact repo checkout before native-performance claims.
    """
    import time
    import torch
    from .native_intervention_factors import factor_loss
    from .native_verifier_feedback_v46 import equivalence_loss
    if type(steps) is not int or not 1 <= steps <= 300 or type(seed) is not int or type(batch) is not int or batch < 1:
        raise ValueError('BAD_OPTIMIZATION_BUDGET')
    if not 0 < weight <= 5:
        raise ValueError('BAD_ANCHOR_WEIGHT')
    if len(transitions) != 512 or len(feedback) != 512:
        raise ValueError('V46_BUDGET_MUST_MATCH')
    anchors = infer_verifier_anchors(transitions, feedback)
    model.support = frozenset(int(v) for q in transitions for item in q[:3] for v in item)
    if any(int(v) not in model.support for pair in feedback for item in pair[:2] for v in item):
        raise ValueError('EXTENDED_VERIFIER_VOCAB')
    triples = [torch.tensor([row[k] for row in transitions], dtype=torch.long) for k in range(3)]
    action_ids = torch.tensor([row[3] for row in transitions], dtype=torch.long)
    pairs = [torch.tensor([row[k] for row in feedback], dtype=torch.long) for k in range(2)]
    channels = torch.tensor([row[2] for row in feedback], dtype=torch.long)
    equal = torch.tensor([row[3] for row in feedback], dtype=torch.long)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.012, weight_decay=0)
    rng = torch.Generator().manual_seed(seed * 101 + 46)
    start = time.process_time()
    for i in range(steps):
        idx = torch.randint(len(transitions), (batch,), generator=rng)
        loss = factor_loss(model, triples[0][idx], triples[1][idx], triples[2][idx], action_ids[idx])
        loss = loss + equivalence_loss(model, pairs[0][idx], pairs[1][idx], channels[idx], equal[idx])
        # Per-step deterministic anchors; no extra verifier labels requested.
        loss = loss + weight * graph_anchor_loss(model, anchors, batch_size=batch,
                                                seed=seed * 1009 + i)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return {
        'optimizer_steps':steps,'action_presentations':steps * batch,
        'verifier_presentations':steps * batch,'pseudo_anchor_presentations':4 * steps * batch,
        'extra_model_forward_batches_per_step':4,
        'distinct_action_labels_available':len(transitions),
        'distinct_verifier_bits_available':len(feedback),
        'extra_ground_truth_factor_bits':0,
        'anchor_memory_rows':sum(len(x.anchors) for x in anchors),
        'anchors':tuple({'channel':x.channel,'largest_component':x.verified_component_size,
                         'components':x.component_count,'refused_vertices':x.refused_vertices,
                         'sha256':x.anchor_sha256} for x in anchors),
        'trainable_parameter_slots':sum(p.numel() for p in params),
        'cpu_seconds':time.process_time()-start,
    }
