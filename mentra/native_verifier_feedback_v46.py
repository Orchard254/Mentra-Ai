"""V46: verified *pairwise factor equivalence* for native QKV LoRA.

Experimental, synthetic, explicitly supervised. The teacher reveals one Boolean
same/different answer for a chosen factor, never either example's factor value.
This is extra privileged supervision and NOT unconstrained representation learning.
"""
from __future__ import annotations

import copy
import json
import platform
import random
import time
from itertools import product
from pathlib import Path

import torch
from torch.nn import functional as F

DEV_SEEDS = (64701, 64702, 64703)
FRESH_SEEDS = (64801, 64802, 64803, 64804, 64805)
ARMS = (
    'source_feedback', 'scratch_feedback', 'source_head_feedback',
    'source_scrambled_feedback', 'source_action_only', 'scratch_action_only',
)
SOURCE_STEPS = 200
FACTOR_STEPS = 300
PAIR_COUNT = 512
BATCH = 64
# Held out from NEW factor-learning transitions and verifier comparisons.
# They are not withheld from AGENT source pretraining, token vocabulary or audit.
HELDOUT_STATES = frozenset(((0, 0, 0, 0), (0, 1, 1, 1),
                            (1, 0, 1, 1), (1, 1, 0, 0)))


def state(row):
    """Teacher-side hidden factor state; never supplied to encoder or loss."""
    return (row.voice, row.verb % 2, row.negative, row.past)


def allowed(row):
    return state(row) not in HELDOUT_STATES


def examples(seed, part):
    from .native_relational_chain import Sentence
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS or part not in ('train', 'val', 'test'):
        raise ValueError('INVALID_SEED_OR_PART')
    offsets = list(range(1, 8))
    random.Random(f'V46_OFFSETS|{seed}').shuffle(offsets)
    selected = {'train': offsets[:4], 'val': offsets[4:5], 'test': offsets[5:]}[part]
    n = {'train': 8, 'val': 12, 'test': 8}[part]
    rng = random.Random(f'V46_ROWS|{seed}|{part}')
    rows = []
    for delta in selected:
        for a in range(8):
            b = (a + delta) % 8
            options = [Sentence(a, b, v, voice, neg, past)
                       for v, voice, neg, past in product(range(4), range(2), range(2), range(2))]
            rng.shuffle(options)
            rows.extend(options[:n])
    rng.shuffle(rows)
    return tuple(rows)


def action_triplets(seed, train_rows, count=PAIR_COUNT):
    from .native_lora_factors import toggle_involution
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS or type(count) is not int or count < 16 or count % 4:
        raise ValueError('INVALID_TRIPLET_CONFIGURATION')
    pools = {}
    for a in range(4):
        pools[a] = [(row, toggle_involution(row, a)) for row in train_rows
                    if allowed(row) and allowed(toggle_involution(row, a))]
        if not pools[a]:
            raise ValueError('NO_ACTION_COVERAGE')
    rng = random.Random(f'V46_TRIPLETS|{seed}')
    triples = []
    for _ in range(count // 4):
        for action in range(4):
            before, after = rng.choice(pools[action])
            restored = toggle_involution(after, action)
            if restored != before:
                raise AssertionError('INTERVENTION_NOT_INVOLUTIVE')
            triples.append((before.tokens(), after.tokens(), restored.tokens(), action))
    rng.shuffle(triples)
    return tuple(triples)


def verifier_pairs(seed, train_rows, count=PAIR_COUNT):
    """A balanced teacher: one pair, specified factor, one equality bit per call.

    Each factor has 64 equal and 64 unequal pairs for count=512. The teacher
    uses hidden states to generate labels, but only returns the equality bit.
    Pair rows and both labels are entirely in the factor-training split.
    """
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS or type(count) is not int or count < 16 or count % 8:
        raise ValueError('INVALID_VERIFIER_CONFIGURATION')
    pool = tuple(row for row in train_rows if allowed(row))
    rng = random.Random(f'V46_VERIFIER_PAIRS|{seed}')
    groups = {(factor, value): [r for r in pool if state(r)[factor] == value]
              for factor in range(4) for value in (0, 1)}
    if any(len(v) < 2 for v in groups.values()):
        raise ValueError('INADEQUATE_EQUIVALENCE_COVERAGE')
    samples = []
    for _ in range(count // 8):
        for factor in range(4):
            for equal in (0, 1):
                value = rng.randrange(2)
                before = rng.choice(groups[(factor, value)])
                choices = groups[(factor, value if equal else 1 - value)]
                if equal:
                    choices = [r for r in choices if r != before]
                after = rng.choice(choices)
                samples.append((before.tokens(), after.tokens(), factor, equal))
    rng.shuffle(samples)
    return tuple(samples)


def validate_feedback(pairs, train_rows):
    """Read-only teacher audit; do not invoke from the learner's objective."""
    mapping = {row.tokens(): state(row) for row in train_rows if allowed(row)}
    counts = {(j, eq): 0 for j in range(4) for eq in (0, 1)}
    for a, b, j, eq in pairs:
        if a not in mapping or b not in mapping or j not in range(4) or eq not in (0, 1):
            raise AssertionError('INVALID_VERIFIER_PAIR')
        if int(mapping[a][j] == mapping[b][j]) != eq:
            raise AssertionError('INVALID_VERIFIER_TRUTH')
        counts[(j, eq)] += 1
    if len(set(counts.values())) != 1:
        raise AssertionError('UNBALANCED_VERIFIER_FEEDBACK')
    return counts


def scramble_feedback(pairs, seed):
    """Shuffle balanced equality labels within each factor, not row pairs."""
    rng = random.Random(f'V46_SCRAMBLE|{seed}')
    copied = list(pairs)
    for factor in range(4):
        indices = [i for i, record in enumerate(copied) if record[2] == factor]
        labels = [copied[i][3] for i in indices]
        rng.shuffle(labels)
        for i, label in zip(indices, labels):
            a, b, j, _ = copied[i]
            copied[i] = (a, b, j, label)
    return tuple(copied)


def equivalence_loss(model, a, b, factor, equal):
    """Sign-invariant contrastive pair agreement; no pointwise bit labels."""
    if a.ndim != 2 or b.shape != a.shape or a.shape[1] != 8:
        raise ValueError('INVALID_PAIR_TENSORS')
    if factor.shape != (len(a),) or equal.shape != (len(a),):
        raise ValueError('INVALID_FEEDBACK_SHAPES')
    if torch.any((factor < 0) | (factor >= 4)) or torch.any((equal != 0) & (equal != 1)):
        raise ValueError('INVALID_FEEDBACK_LABELS')
    fa = model(a).gather(1, factor[:, None]).squeeze(1)
    fb = model(b).gather(1, factor[:, None]).squeeze(1)
    sign = equal.to(fa.dtype).mul(2).sub(1)
    return F.softplus(-4 * sign * fa * fb).mean()


def fit_with_feedback(model, transitions, feedback, seed, steps, use_feedback=True):
    """Exactly 300 steps for every arm; feedback usage charged explicitly."""
    from .native_intervention_factors import factor_loss
    if type(steps) is not int or not 1 <= steps <= FACTOR_STEPS:
        raise ValueError('INVALID_FACTOR_BUDGET')
    if len(transitions) != PAIR_COUNT or len(feedback) != PAIR_COUNT:
        raise ValueError('UNMATCHED_ANNOTATION_POOL')
    model.support = frozenset(int(v) for triple in transitions for seq in triple[:3] for v in seq)
    # The feedback pool must not silently extend vocabulary support.
    if any(int(v) not in model.support for pair in feedback for seq in pair[:2] for v in seq):
        raise ValueError('VERIFIER_EXTENDED_VOCABULARY')
    source = [torch.tensor([row[j] for row in transitions], dtype=torch.long)
              for j in (0, 1, 2)]
    ids = torch.tensor([row[3] for row in transitions], dtype=torch.long)
    a = torch.tensor([row[0] for row in feedback], dtype=torch.long)
    b = torch.tensor([row[1] for row in feedback], dtype=torch.long)
    factor = torch.tensor([row[2] for row in feedback], dtype=torch.long)
    equality = torch.tensor([row[3] for row in feedback], dtype=torch.long)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.012, weight_decay=0)
    gen = torch.Generator().manual_seed(seed * 101 + 46)
    elapsed = time.process_time()
    for _ in range(steps):
        idx = torch.randint(len(transitions), (BATCH,), generator=gen)
        loss = factor_loss(model, source[0][idx], source[1][idx], source[2][idx], ids[idx])
        if use_feedback:
            loss = loss + equivalence_loss(model, a[idx], b[idx], factor[idx], equality[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return {
        'steps': steps, 'action_presentations': steps * BATCH,
        'verifier_presentations': steps * BATCH if use_feedback else 0,
        'distinct_action_triplets': len(transitions),
        'distinct_teacher_equivalence_labels_available': len(feedback),
        'distinct_teacher_equivalence_labels_used': len(feedback) if use_feedback else 0,
        'trainable_slots': sum(p.numel() for p in params),
        'cpu_process_seconds': time.process_time() - elapsed,
    }


def non_affine_refusal_control():
    """Synthetic teacher-only truth table: conjunction must reject affine fit."""
    from .native_factor_sidecar import fit_affine_gf2
    bits = torch.tensor(list(product(range(2), repeat=4)), dtype=torch.long)
    labels = (bits[:, 2] & bits[:, 3]).long()
    return fit_affine_gf2(bits, labels, tuple(range(len(bits)))) is None


def study_seed(seed, source_steps=SOURCE_STEPS, factor_steps=FACTOR_STEPS, arms=ARMS):
    from .native_relational_chain import RoutedMentra, learn, correct, tensors, digest
    from .native_lora_factors import NativeAttentionLoRAFactors, predicted_factors, task_laws, factor_accuracy
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    if type(source_steps) is not int or not 1 <= source_steps <= SOURCE_STEPS or type(factor_steps) is not int or not 1 <= factor_steps <= FACTOR_STEPS:
        raise ValueError('INVALID_BUDGET')
    if not arms or len(set(arms)) != len(arms) or any(a not in ARMS for a in arms):
        raise ValueError('INVALID_ARM')
    torch.set_num_threads(2)
    rows = {part: examples(seed, part) for part in ('train', 'val', 'test')}
    old = {part: tensors(rs, 0) for part, rs in rows.items()}
    initial = RoutedMentra(seed)
    initial.add_route(seed, 0)
    source = copy.deepcopy(initial)
    first, _ = learn(source, 0, old['train'], old['val'], seed, 0, source_steps, True)
    qualified = first is not None and correct(source, old['val'], 0) >= 92
    old_right = correct(source, old['test'], 0)
    source_hash, route_hash = digest(source.native.parameters()), digest(source.route_params(0))
    transitions = action_triplets(seed, rows['train'])
    feedback = verifier_pairs(seed, rows['train'])
    validate_feedback(feedback, rows['train'])
    for triple in transitions:
        if tuple(triple[0]) != tuple(triple[2]):
            raise AssertionError('NON_INVOLUTIVE_TRIPLE')
    if not non_affine_refusal_control():
        raise AssertionError('NON_AFFINE_FALSE_ACCEPT')
    results = {}
    for arm in arms:
        scratch = arm.startswith('scratch')
        base = copy.deepcopy(initial if scratch else source)
        rank = 0 if arm == 'source_head_feedback' else 4
        model = NativeAttentionLoRAFactors(base, seed, rank)
        use_feedback = not arm.endswith('action_only')
        used = scramble_feedback(feedback, seed) if arm == 'source_scrambled_feedback' else feedback
        cost = fit_with_feedback(model, transitions, used, seed, factor_steps, use_feedback)
        if digest(base.native.parameters()) != digest((initial if scratch else source).native.parameters()):
            raise AssertionError('FACTOR_UPDATED_NATIVE_BASE')
        factors = {part: predicted_factors(model, torch.tensor([r.tokens() for r in rs], dtype=torch.long))
                   for part, rs in rows.items()}
        stages, _, _ = task_laws(factors, rows, seed)
        heldout = [i for i, row in enumerate(rows['test']) if not allowed(row)]
        predicted = factors['test']
        truth = torch.tensor([state(row) for row in rows['test']], dtype=torch.long)
        heldout_recovery = []
        for j in range(4):
            if heldout:
                matches = int((predicted[heldout, j] == truth[heldout, j]).sum())
                heldout_recovery.append(max(matches, len(heldout) - matches))
            else:
                heldout_recovery.append(None)
        results[arm] = {
            'complete_chain': all(s['coverage'] == 128 and s['right'] >= 122 for s in stages),
            'new_correct': sum(s['right'] for s in stages[1:]),
            'new_covered': sum(s['coverage'] for s in stages[1:]),
            'possible_new': 640, 'stages': stages,
            'factor_accuracy_audit': factor_accuracy(model, rows['test']),
            'heldout_state_examples': len(heldout),
            'heldout_factor_recovery_up_to_sign': heldout_recovery,
            'factor_cost': cost, 'frozen_base_intact': True,
            'old_labels_replayed': 0, 'source_pretrain_charged': not scratch,
        }
    if digest(source.native.parameters()) != source_hash or digest(source.route_params(0)) != route_hash or correct(source, old['test'], 0) != old_right:
        raise AssertionError('OLD_SOURCE_RETENTION_FAILED')
    return {'seed': seed, 'source_qualified': qualified, 'source_first_mastery': first,
            'source_val_correct': correct(source, old['val'], 0),
            'source_test_correct': old_right,
            'source_digest_unchanged': True, 'old_route_digest_unchanged': True,
            'source_steps': source_steps, 'source_presentations': source_steps * 32,
            'teacher_label_budget': {'old_train': 256, 'old_val': 96,
                                     'new_action_ids': PAIR_COUNT, 'new_equivalence_bits': PAIR_COUNT,
                                     'task_law_queries_per_arm_max': 48},
            'all_heldout_states_absent_in_factor_training': True,
            'non_affine_control_refused': True, 'runs': results}


def study(seeds, source_steps=SOURCE_STEPS, factor_steps=FACTOR_STEPS):
    if not seeds or len(seeds) != len(set(seeds)) or any(type(s) is not int or s not in DEV_SEEDS + FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_SEEDS')
    reports = [study_seed(seed, source_steps, factor_steps) for seed in seeds]
    return {'study': 'V46_VERIFIED_PAIRWISE_FEEDBACK_NATIVE_LORA',
            'seeds': list(seeds), 'arms': list(ARMS), 'records': reports,
            'summary': {arm: {'complete_chains': sum(int(r['runs'][arm]['complete_chain']) for r in reports),
                              'new_correct': sum(r['runs'][arm]['new_correct'] for r in reports),
                              'new_covered': sum(r['runs'][arm]['new_covered'] for r in reports),
                              'possible_new': 640 * len(reports)} for arm in ARMS},
            'environment': {'python': platform.python_version(), 'torch': torch.__version__},
            'interpretation_limits': ['Teacher factor-identity indexing and binary equal/different labels are supplied',
                                      'Native pretraining is charged and does not see factor-heldout exclusion',
                                      'Old skill retention is frozen-route isolation only',
                                      'Hand-engineered affine downstream tasks, no open-language learning']}


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=('dev', 'fresh'), required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--source-steps', type=int, default=SOURCE_STEPS)
    p.add_argument('--factor-steps', type=int, default=FACTOR_STEPS)
    args = p.parse_args()
    result = study(DEV_SEEDS if args.phase == 'dev' else FRESH_SEEDS, args.source_steps, args.factor_steps)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
