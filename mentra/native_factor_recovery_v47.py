"""V47 experimental native V46 repair: action-localized, normalized factor reader.

IMPORTANT: This is a bounded *development* hypothesis, not general learning.
The AGENT pretrained model is frozen and original source cost is charged.
No true factor-state bits are fed to gradient updates. Factor channel identities,
intervention labels and the fixed four-binary-factor grammar are supplied.
All additional pseudo labels are inferred from V46's already-labelled pairs.

The integrated runner must be executed on the EXACT repository checkout and
existing V46 development seeds before native-recovery claims can be confirmed.
"""
from __future__ import annotations
import copy
import hashlib
import json
import platform
import time
from pathlib import Path
import torch
from torch import nn
from .verifier_graph_v47 import infer_verifier_anchors, graph_anchor_loss

DEV_SEEDS = (64701, 64702, 64703)
SEALED_V46_SEEDS = (64801, 64802, 64803, 64804, 64805)
SOURCE_STEPS = 200
FACTOR_STEPS = 50
BATCH_SIZE = 64
ARMS = ('pretrained_repaired', 'scratch_repaired', 'pretrained_baseline', 'scratch_baseline')


def infer_token_positions(transitions):
    """Use action-linked *input differences*, not teacher factor-state bits.

    The action labels identify the channel and are privileged supervision.
    An action-specific token position is selected by its relative change rate.
    """
    change = torch.zeros(4, 8)
    counts = torch.zeros(4)
    if not transitions:
        raise ValueError('EMPTY_ACTION_POOL')
    for before, after, restored, action in transitions:
        if type(action) is not int or action not in range(4):
            raise ValueError('INVALID_ACTION_ID')
        if len(before) != 8 or len(after) != 8 or tuple(before) != tuple(restored):
            raise ValueError('INVALID_INTERVENTION_TRIPLE')
        counts[action] += 1
        change[action] += torch.tensor([float(a != b) for a, b in zip(before, after)])
    if bool((counts == 0).any()):
        raise ValueError('MISSING_ACTION_TYPE')
    rate = change / counts[:, None]
    locations = []
    for j in range(4):
        contrast = rate[j] - rate[[k for k in range(4) if k != j]].mean(0)
        contrast[0] = -1
        contrast[7] = -1
        for used in locations:
            contrast[used] = -1
        loc = int(contrast.argmax())
        if float(contrast[loc]) <= 0:
            raise ValueError('AMBIGUOUS_ACTION_POSITION')
        locations.append(loc)
    return tuple(locations)


class NativeNormalizedActionReader(nn.Module):
    """Train only 100 native-feature readout values; norm from unlabeled pool."""
    def __init__(self, source, seed, transitions, feedback):
        super().__init__()
        if type(seed) is not int or seed not in DEV_SEEDS:
            raise ValueError('PROTECTED_OR_UNREGISTERED_SEED')
        if len(transitions) != 512 or len(feedback) != 512:
            raise ValueError('V46_ANNOTATION_BUDGET_MISMATCH')
        self.native = source.native
        for p in self.native.parameters():
            p.requires_grad_(False)
        self.positions = infer_token_positions(transitions)
        self.support = frozenset(int(t) for triple in transitions for row in triple[:3] for t in row)
        if any(int(t) not in self.support for rec in feedback for row in rec[:2] for t in row):
            raise ValueError('VERIFIER_EXTENDED_TRAINING_SUPPORT')
        # The support pool contains input observations only, not hidden states.
        train_rows = sorted({tuple(row) for rec in transitions for row in rec[:2]} |
                            {tuple(row) for rec in feedback for row in rec[:2]})
        n = self.native
        with torch.no_grad():
            n.eval()
            x = torch.tensor(train_rows, dtype=torch.long)
            token = x.clone()
            token[:, -1] = 0
            pos = torch.arange(8)
            z = n.final_norm(n.blocks(n.token_embedding(token) + n.position_embedding(pos)[None]))
            features = z[:, list(self.positions)]
            mean = features.mean(0)
            scale = features.std(0, unbiased=False).clamp_min(.01)
        self.register_buffer('feature_mean', mean)
        self.register_buffer('feature_scale', scale)
        self.unlabeled_calibration_states = len(train_rows)
        torch.manual_seed(seed + 6610)
        self.head = nn.ModuleList(nn.Linear(n.cfg.d_model, 1) for _ in range(4))

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 8 or x.dtype != torch.long:
            raise ValueError('INVALID_EIGHT_TOKEN_INPUT')
        if self.support is not None and any(int(t) not in self.support for t in x.flatten()):
            raise ValueError('UNSUPPORTED_TOKEN')
        token = x.clone()
        token[:, -1] = 0
        n = self.native
        z = n.final_norm(n.blocks(n.token_embedding(token) +
                                  n.position_embedding(torch.arange(8, device=x.device))[None]))
        projected = (z[:, list(self.positions)] - self.feature_mean) / self.feature_scale
        return torch.cat([head(projected[:, j]) for j, head in enumerate(self.head)], dim=1).tanh()


def train_anchors(model, transitions, feedback, seed, *, steps=FACTOR_STEPS):
    """One anchor loss; no supervised bit targets, no native-weight updates."""
    if type(seed) is not int or seed not in DEV_SEEDS or type(steps) is not int or not 1 <= steps <= 300:
        raise ValueError('PROTECTED_OR_INVALID_TRAINING_BUDGET')
    if len(transitions) != 512 or len(feedback) != 512:
        raise ValueError('V46_ANNOTATION_BUDGET_MISMATCH')
    anchors = infer_verifier_anchors(transitions, feedback)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=.012, weight_decay=0)
    start = time.process_time()
    for step in range(steps):
        loss = graph_anchor_loss(model, anchors, batch_size=BATCH_SIZE,
                                 seed=seed * 1009 + step)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return {'optimizer_steps': steps, 'pseudo_anchor_presentations': 4 * steps * BATCH_SIZE,
            'distinct_teacher_action_records': len(transitions),
            'distinct_teacher_equivalence_bits': len(feedback),
            'extra_direct_factor_state_labels': 0,
            'graph_edges_processed': 4 * len(transitions) + len(feedback),
            'graph_component_sizes': [a.verified_component_size for a in anchors],
            'graph_refused_unconnected_vertices': [a.refused_vertices for a in anchors],
            'persisted_anchor_rows': sum(len(a.anchors) for a in anchors),
            'feature_calibration_unlabeled_states': model.unlabeled_calibration_states,
            'readout_trainable_params': sum(p.numel() for p in params),
            'cpu_seconds': time.process_time() - start}


def run_development_seed(seed, arms=ARMS):
    """Native exact-repository runner. Only historical V46 development seeds."""
    if type(seed) is not int or seed not in DEV_SEEDS or not arms or any(a not in ARMS for a in arms):
        raise ValueError('ONLY_EXISTING_V46_DEVELOPMENT_SEEDS')
    from . import native_verifier_feedback_v46 as v46
    from .native_relational_chain import RoutedMentra, learn, tensors, correct, digest
    from .native_lora_factors import NativeAttentionLoRAFactors
    from .native_factor_sidecar import predicted_factors, factor_accuracy, task_laws
    torch.set_num_threads(2)
    rows = {part: v46.examples(seed, part) for part in ('train', 'val', 'test')}
    old = {part: tensors(rows[part], 0) for part in rows}
    initial = RoutedMentra(seed)
    initial.add_route(seed, 0)
    source = copy.deepcopy(initial)
    first, _ = learn(source, 0, old['train'], old['val'], seed, 0, SOURCE_STEPS, True)
    source_val = correct(source, old['val'], 0)
    source_test = correct(source, old['test'], 0)
    native_digest = digest(source.native.parameters())
    route_digest = digest(source.route_params(0))
    transitions = v46.action_triplets(seed, rows['train'])
    feedback = v46.verifier_pairs(seed, rows['train'])
    v46.validate_feedback(feedback, rows['train'])
    results = {}
    for arm in arms:
        is_repaired = arm.endswith('repaired')
        pretrained = arm.startswith('pretrained')
        base = copy.deepcopy(source if pretrained else initial)
        if is_repaired:
            model = NativeNormalizedActionReader(base, seed, transitions, feedback)
            cost = train_anchors(model, transitions, feedback, seed)
        else:
            model = NativeAttentionLoRAFactors(base, seed, rank=4)
            cost = v46.fit_with_feedback(model, transitions, feedback, seed, 300, True)
        if pretrained and digest(base.native.parameters()) != native_digest:
            raise AssertionError('NATIVE_SOURCE_WEIGHTS_CHANGED')
        factors = {
            part: predicted_factors(model, torch.tensor([s.tokens() for s in rs], dtype=torch.long))
            for part, rs in rows.items()
        }
        stages, _, _ = task_laws(factors, rows, seed)
        results[arm] = {
            'factor_accuracy': factor_accuracy(model, rows['test']),
            'stages': stages,
            'complete_chain': all(x['coverage'] == 128 and x['right'] >= 122 for x in stages),
            'new_five_correct': sum(x['right'] for x in stages[1:]),
            'new_five_covered': sum(x['coverage'] for x in stages[1:]),
            'possible_new': 640,
            'factor_training_cost': cost,
            'source_pretraining_paid': pretrained,
            'source_optimizer_steps_charged': SOURCE_STEPS if pretrained else 0,
            'old_source_examples_replayed_with_labels': 0,
            'test_labels_in_factor_optimizer': 0,
        }
    if (digest(source.native.parameters()) != native_digest or
            digest(source.route_params(0)) != route_digest or
            correct(source, old['test'], 0) != source_test):
        raise AssertionError('ORIGINAL_SOURCE_SKILL_CHANGED')
    return {'seed': seed, 'source_first_mastery': first,
            'source_validation_correct': source_val, 'source_test_correct': source_test,
            'source_qualified': first is not None and source_val >= 92,
            'source_digest_unchanged': True, 'results': results,
            'interpretation': 'V47 native SOURCE-DERIVED repair; not neural shared-weight continual learning'}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(DEV_SEEDS))
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or any(s not in DEV_SEEDS for s in args.seeds):
        raise ValueError('DEVELOPMENT_ONLY_NEVER_FRESH')
    records = [run_development_seed(seed) for seed in args.seeds]
    data = {'study': 'V47_NATIVE_GRAPH_CONDITIONED_READER', 'phase': 'development',
            'fresh_seed_execution': False, 'records': records,
            'environment': {'python': platform.python_version(), 'torch': torch.__version__},
            'limits': ['Privileged intervention identity and 4-bit factor grammar',
                       'Original source native weights remain frozen',
                       'No old-source-labeled rehearsal after pretraining',
                       'Rule family is engineered affine GF(2)',
                       'Total source/graph/normalization costs explicitly charged']}
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'summary': {
        arm: {'complete_chains': sum(int(rec['results'][arm]['complete_chain']) for rec in records),
              'new_correct': sum(rec['results'][arm]['new_five_correct'] for rec in records),
              'new_covered': sum(rec['results'][arm]['new_five_covered'] for rec in records),
              'possible_new': 640 * len(records)}
        for arm in ARMS}}, sort_keys=True))


if __name__ == '__main__':
    main()
