"""V46 dev-only pretrained checkpoint and factor readability diagnostic.

Original exact-Git-blob source model and unchanged training schedule.
Privileged factor labels are used ONLY by read-only *diagnostic* ridge probes.
No factor supervision is added to source or V46/V47 model training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mentra import native_verifier_feedback_v46 as v46
from mentra.native_relational_chain import RoutedMentra, tensors, correct, digest, BATCH, LR
from scripts.diagnose_v46_mkldnn_phases import verify_locked_sources

DEV_SEED = 64703
CHECKPOINT_STEPS = (0, 20, 80, 200)
FEATURE_KINDS = ('embedding', 'block', 'final_norm')
PROBE_KINDS = ('pooled', 'localized', 'all_tokens')
PROBE_RIDGE = 1.0


def assert_seed(seed):
    if type(seed) is not int or seed != DEV_SEED or seed in v46.FRESH_SEEDS:
        raise ValueError('ONLY_V46_DEV_SEED_64703')


def git_digest(model):
    return {'native': digest(model.native.parameters()), 'route': digest(model.route_params(0))}


def features(model, xs):
    """Raw native hidden states without calling any teacher or factor labels."""
    model.eval()
    with torch.no_grad():
        masked = xs.clone()
        masked[:, -1] = 0
        native = model.native
        positions = torch.arange(8)
        z = native.token_embedding(masked) + native.position_embedding(positions)[None]
        b = native.blocks(z)
        n = native.final_norm(b)
        return {'embedding': z[:, :7].clone(),
                'block': b[:, :7].clone(),
                'final_norm': n[:, :7].clone()}


def matrix(states, kind, factor):
    if kind == 'pooled':
        return states.mean(1)
    if kind == 'localized':
        return states[:, (1, 3, 5, 6)[factor], :]
    if kind == 'all_tokens':
        return states.flatten(1)
    raise ValueError('BAD_PROBE_FEATURE_KIND')


def ridge_predict(train_x, train_y, test_x, *, strength=PROBE_RIDGE):
    """L2 linear diagnostic; labels never backprop into pretrained source weights."""
    if (train_x.ndim != 2 or test_x.ndim != 2 or train_x.shape[1] != test_x.shape[1]
        or train_y.ndim != 1 or train_x.shape[0] != train_y.shape[0]):
        raise ValueError('MALFORMED_DIAGNOSTIC_INPUT')
    mean = train_x.mean(0)
    scale = train_x.std(0, unbiased=False).clamp_min(0.01)
    x = torch.cat(((train_x - mean) / scale,
                    torch.ones(train_x.shape[0], 1)), -1).double()
    test = torch.cat(((test_x - mean) / scale,
                      torch.ones(test_x.shape[0], 1)), -1).double()
    y = train_y.double() * 2 - 1
    gram = x.T @ x
    penalty = torch.eye(gram.shape[0], dtype=gram.dtype) * strength
    penalty[-1, -1] = 0  # Intercept is unpenalized.
    w = torch.linalg.solve(gram + penalty, x.T @ y)
    return test @ w


def make_diagnostic_rows(rows, source, kind):
    """Ground truths are only used for a read-only probe's target."""
    t = torch.tensor([v46.state(s) for s in rows['train']], dtype=torch.float64)
    test = torch.tensor([v46.state(s) for s in rows['test']], dtype=torch.float64)
    train_x = torch.tensor([s.tokens() for s in rows['train']], dtype=torch.long)
    test_x = torch.tensor([s.tokens() for s in rows['test']], dtype=torch.long)
    h_train = features(source, train_x)[kind]
    h_test = features(source, test_x)[kind]
    return t, test, h_train, h_test


def score_probes(rows, source):
    results = {}
    for layer in FEATURE_KINDS:
        ytrain, ytest, xtrain, xtest = make_diagnostic_rows(rows, source, layer)
        layer_results = {}
        for style in PROBE_KINDS:
            by_channel = []
            for f in range(4):
                values = ridge_predict(matrix(xtrain, style, f), ytrain[:, f],
                                       matrix(xtest, style, f))
                predicted = (values > 0).long()
                correct = int((predicted == ytest[:, f]).sum())
                by_channel.append(correct)
            layer_results[style] = {'correct_per_factor': by_channel,
                                    'denominator_per_factor': len(xtest),
                                    'privileged_posthoc_training_labels': len(xtrain) * 4,
                                    'rule_labels_added_to_model_training': 0}
        results[layer] = layer_results
    return results


def train_checkpoints(seed, source_mkldnn, rows):
    assert_seed(seed)
    torch.backends.mkldnn.enabled = source_mkldnn
    old = {part: tensors(rows[part], 0) for part in rows}
    source = RoutedMentra(seed)
    source.add_route(seed, 0)
    params = list(source.route_params(0)) + list(source.native.parameters())
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0)
    rng = torch.Generator().manual_seed(seed * 1000)
    train_x, train_y = old['train']
    checkpoints = []
    checkpoint_weights = []
    checkpoint_hidden = []
    for step in range(max(CHECKPOINT_STEPS) + 1):
        if step in CHECKPOINT_STEPS:
            source_scores = {'validation': correct(source, old['val'], 0),
                             'test': correct(source, old['test'], 0)}
            checkpoints.append({'step': step, 'source_correct': source_scores,
                                'hashes': git_digest(source),
                                'readability': score_probes(rows, source)})
            checkpoint_weights.append(torch.cat([p.detach().flatten().clone()
                                for p in list(source.native.parameters())
                                + list(source.route_params(0))]))
            test_tokens = torch.tensor([r.tokens() for r in rows['test']], dtype=torch.long)
            checkpoint_hidden.append(features(source, test_tokens)['final_norm'])
        if step == max(CHECKPOINT_STEPS):
            break
        source.train()
        indices = torch.randint(len(train_y), (BATCH,), generator=rng)
        loss = F.cross_entropy(source(train_x[indices], 0), train_y[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return source, checkpoints, checkpoint_weights, checkpoint_hidden


def summarize(result):
    on, off = result['records']
    if [r['step'] for r in on['checkpoints']] != list(CHECKPOINT_STEPS):
        raise AssertionError('MISSING_SOURCE_CHECKPOINTS')
    if [r['step'] for r in off['checkpoints']] != list(CHECKPOINT_STEPS):
        raise AssertionError('MISSING_SOURCE_CHECKPOINTS')
    if on['checkpoints'][0]['hashes'] != off['checkpoints'][0]['hashes']:
        raise AssertionError('DIFFERENT_INITIAL_MODELS')
    if on['checkpoints'][-1]['hashes'] == off['checkpoints'][-1]['hashes']:
        raise AssertionError('SOURCE_HASH_MUST_DIVERGE')
    if any(z['source_correct']['test'] != 128 for z in (on['checkpoints'][-1], off['checkpoints'][-1])):
        raise AssertionError('SOURCE_MASTERED_TEST_REQUIRED')
    return {
        'initial_weights_identical': True,
        'final_weights_different': True,
        'final_source_test_correct_each': 128,
        'readability_at_step_200': {
            str(r['source_mkldnn']): r['checkpoints'][-1]['readability'] for r in result['records']},
    }


def run(seed=DEV_SEED):
    assert_seed(seed)
    root = Path(__file__).resolve().parents[1]
    locked = verify_locked_sources(root)
    torch.set_num_threads(2)
    original = torch.backends.mkldnn.enabled
    rows = {part: v46.examples(seed, part) for part in ('train', 'val', 'test')}
    records = []
    paired_weights, paired_hidden = [], []
    try:
        for active in (True, False):
            _, ckpts, weights, hidden = train_checkpoints(seed, active, rows)
            records.append({'source_mkldnn': active, 'checkpoints': ckpts})
            paired_weights.append(weights)
            paired_hidden.append(hidden)
    finally:
        torch.backends.mkldnn.enabled = original
    result = {'study': 'V46_NATIVE_SOURCE_CHECKPOINT_READABILITY_DEV',
              'seed': seed,
              'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                              'threads': torch.get_num_threads(), 'backend': 'cpu'},
              'locked_source_blobs': locked,
              'checkpoints': list(CHECKPOINT_STEPS),
              'diagnostic_probe': {'ridge_lambda': PROBE_RIDGE,
                                   'training_labels_used_only_for_probe': True,
                                   'privileged_factor_positions_used_for_localized_probe': True,
                                   'evaluation_split': 'test',
                                   'model_gradients_from_probe': 0,
                                   'do_not_compare_as_operational_performance': True},
              'records': records, 'fresh_seed_execution': False,
              'limitations': ['Not historical PyTorch 2.15 CPU runtime',
                              'Factor bit labels used to fit read-only diagnostic probes, never learner',
                              'Evaluation of training checkpoints on test set diagnostic only: no model selection',
                              'Only seed 64703, from pre-existing development set']}
    result['summary'] = summarize(result)
    divergences = []
    for idx, step in enumerate(CHECKPOINT_STEPS):
        first, second = paired_weights[0][idx], paired_weights[1][idx]
        a, b = paired_hidden[0][idx], paired_hidden[1][idx]
        divergences.append({'step': step,
            'parameter_l2': float(torch.linalg.vector_norm(first - second)),
            'parameter_relative_l2': float(torch.linalg.vector_norm(first - second) /
                                            torch.linalg.vector_norm(first).clamp_min(1e-12)),
            'parameter_max_abs_delta': float((first - second).abs().max()),
            'hidden_test_l2': float(torch.linalg.vector_norm(a - b)),
            'hidden_test_max_abs_delta': float((a - b).abs().max()),
            'final_norm_test_factor_count': len(rows['test'])})
    result['summary']['backend_source_divergence'] = divergences
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=DEV_SEED)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    result = run(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'study': result['study'], 'seed': result['seed'],
                      'source_weights_diverge': result['summary']['final_weights_different'],
                      'source_test': result['summary']['final_source_test_correct_each'],
                      'step_200_readability': result['summary']['readability_at_step_200']}, sort_keys=True))


if __name__ == '__main__':
    main()
