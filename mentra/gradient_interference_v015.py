"""V0.15: bounded, training-only gradient interference diagnostic.

No training loop, model promotion, validation or final-test scoring. Measures
answer-token cross-entropy gradients at preserved V0.10 checkpoints and
counterfactual one-step *SGD* perturbations. A negative gradient cosine is a
local prediction of interference, NOT evidence that AdamW caused past failures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from functools import lru_cache
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .order_curriculum import NEW_SKILLS, TRAIN_FORMATS as OLD_ORDER_FORMATS, fresh_vocab as order_vocab
from .order_curriculum import _v08_rehearsal_cases
from .qa_data import QAExample, examples as qa_examples
from .retention_transfer_v014 import TRAIN, lexicons, SOURCES
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .transfer_curriculum import make_pairs, qa_samples
from .workflow import digest

VERSION = 'mentra-v0.15-training-gradient-interference-v1'
SOURCES_TO_TEST = {1412: SOURCES[1412], 1413: SOURCES[1413]}
OLD_ROLES = ('qa_who', 'qa_action', 'grammar_who', 'grammar_action',
             'order_first_who', 'order_last_who', 'order_first_action', 'order_last_action')
NEW_ROLES = tuple(NEW_SKILLS)
PROBED_ROLES = ('grammar_action', 'order_first_who')
REPEATS = 3
BATCH_SIZE = 16
SGD_STEP = 0.005
THREADS = 2


def json_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@lru_cache(maxsize=1)
def cached_training_lexicons():
    """Expensive pure V0.14 exclusion pipeline, generated once per process."""
    return lexicons()


def frozen_protocol() -> dict:
    """Source content is cryptographically fixed; no model inference performed."""
    initial = {
        'version': VERSION, 'sources': {str(seed): {'path': path, 'sha256': digest(Path(path))}
                                      for seed, path in SOURCES_TO_TEST.items()},
        'seed_to_old_grammar': {'1412': 808, '1413': 809},
        'seed_to_old_order': {'1412': 910, '1413': 911},
        'new_train_only_split_sha256': {
            str(seed): hashlib.sha256('\n'.join(cached_training_lexicons()[seed]['train']['actors'] +
                                                      cached_training_lexicons()[seed]['train']['actions']).encode()).hexdigest()
            for seed in SOURCES_TO_TEST},
        'new_roles': NEW_ROLES, 'previous_roles': OLD_ROLES,
        'actual_step_probe_roles': PROBED_ROLES,
        'repeats': REPEATS, 'batch_size': BATCH_SIZE,
        'sgd_virtual_step_size': SGD_STEP, 'torch_threads': THREADS,
        'gradient_loss': 'answer-token-only mean cross entropy, same qa_batch as historical runs',
        'new_data': 'V0.14 TRAIN formats and lexemes only; swaps balanced by seeded draw',
        'prior_data': 'original QA train, V0.8 grammar train, V0.9 order train only',
        'train_probe': 'disjoint draws from each old train pool, never val/test',
        'metric': 'cos(g_new,g_old), dot product, linearized SGD old-loss delta, actual small SGD old-train probe loss delta',
        'sgd_not_optimizer_equivalent': True,
        'checkpoint_mutation_allowed': False, 'new_checkpoint_saved': False,
        'validation_scored': False, 'final_test_scored': False,
        'decision': 'diagnostic only, no weight promotion, follow-up hypothesis must use independent experiment',
        'interpretation': 'gradients at starting weights describe local conflict, not the cause of longer AdamW forgetting',
    }
    # Canonicalize JSON tuples to lists for round-trip equality.
    initial = json.loads(json.dumps(initial))
    initial['protocol_sha256'] = json_hash(initial)
    return initial


def verify_protocol(payload: dict) -> None:
    if payload != frozen_protocol():
        raise ValueError('Frozen protocol changed or source checkpoint digest differs')
    claimed = payload.pop('protocol_sha256')
    try:
        if claimed != json_hash(payload):
            raise ValueError('Invalid frozen protocol checksum')
    finally:
        payload['protocol_sha256'] = claimed


def v09_train_only(seed: int) -> dict[str, list[QAExample]]:
    """Reconstruct historical V0.9 TRAIN samples without making val/test cases."""
    vocab = order_vocab(seed)['train']
    rng = random.Random(seed + 1)
    pool = {skill: [] for skill in NEW_ROLES}
    for _ in range(280):
        a1, a2 = rng.sample(vocab['actors'], 2)
        b1, b2 = rng.sample(vocab['actions'], 2)
        for form in OLD_ORDER_FORMATS:
            examples = qa_samples(form, a1, a2, b1, b2)
            for skill in NEW_ROLES:
                pool[skill].append(examples[skill])
    return pool


def old_pools(seed: int) -> dict[str, list[QAExample]]:
    if seed not in SOURCES_TO_TEST:
        raise ValueError('Unexpected source seed')
    data = qa_examples(1327)['train']
    gram = _v08_rehearsal_cases(808 if seed == 1412 else 809)
    order = v09_train_only(910 if seed == 1412 else 911)
    groups = {'qa_' + role: data[role] for role in ('who', 'action')}
    groups.update({'grammar_' + role: gram[role] for role in ('who', 'action')})
    groups.update({'order_' + role: order[role] for role in NEW_ROLES})
    if set(groups) != set(OLD_ROLES):
        raise AssertionError('Missing historical role')
    if any(len(v) < 2 * BATCH_SIZE for v in groups.values()):
        raise ValueError('Need two disjoint prior train minibatches per repeat')
    return groups


def paired_train_batches(pool: list[QAExample], key: int, n: int = BATCH_SIZE):
    """Distinct example indices for gradient and actual-change probe."""
    if len(pool) < 2*n:
        raise ValueError('Insufficient distinct train examples')
    indices = random.Random(key).sample(range(len(pool)), 2*n)
    return ([pool[i] for i in indices[:n]], [pool[i] for i in indices[n:]])


def new_batch(seed: int, repeat: int, skill: str) -> list[QAExample]:
    if seed not in SOURCES_TO_TEST or skill not in NEW_ROLES or repeat not in range(REPEATS):
        raise ValueError('Unregistered source/repeat/skill')
    words = cached_training_lexicons()[seed]['train']
    pairs = make_pairs(words, seed=seed, stage='train', train_pairs=160)
    rng = random.Random(seed * 1000 + repeat * 37 + NEW_ROLES.index(skill))
    rows = []
    for _ in range(BATCH_SIZE):
        a1, a2, b1, b2 = pairs[rng.randrange(len(pairs))]
        if rng.randrange(2):
            a1, a2, b1, b2 = a2, a1, b2, b1
        form = TRAIN[rng.randrange(len(TRAIN))]
        rows.append(qa_samples(form, a1, a2, b1, b2)[skill])
    return rows


def loss_for(model, items: list[QAExample], token: ByteTokenizer):
    x, y = qa_batch(items, token, 'cpu')
    _, loss = model(x, y)
    return loss


def flat_gradient(model, items: list[QAExample], token: ByteTokenizer):
    """No optimizer, no parameter update. Preserve true tied-parameter identity."""
    model.train()
    params = list(model.parameters())
    loss = loss_for(model, items, token)
    grads = torch.autograd.grad(loss, params)
    vector = torch.cat([g.detach().flatten().to(dtype=torch.float64) for g in grads])
    if not torch.isfinite(vector).all():
        raise FloatingPointError('Nonfinite gradient')
    return float(loss.detach()), vector


def gradient_pair(new: torch.Tensor, old: torch.Tensor) -> dict:
    if new.shape != old.shape or new.ndim != 1 or not new.numel():
        raise ValueError('Gradient vectors must be matched, one-dimensional and nonempty')
    if not torch.isfinite(new).all() or not torch.isfinite(old).all():
        raise FloatingPointError('Nonfinite gradients')
    n, o = torch.linalg.vector_norm(new).item(), torch.linalg.vector_norm(old).item()
    dot = torch.dot(new, old).item()
    cosine = dot / (n*o) if n and o else None
    return {'cosine': cosine, 'dot': dot, 'new_norm': n, 'old_norm': o,
            'predicted_sgd_old_loss_delta': -SGD_STEP * dot,
            'first_order_conflict': bool(dot < 0) if n and o else None}


def virtual_step_loss_change(model, direction: torch.Tensor, items: list[QAExample], token: ByteTokenizer,
                             lr: float = SGD_STEP) -> float:
    """Exact-restore virtual SGD update measured on a *different train minibatch*.

    Not equivalent to AdamW updates, never writes a checkpoint. Tests verify
    all model parameters are restored bitwise even when evaluation fails.
    """
    if lr <= 0 or not math.isfinite(lr):
        raise ValueError('Invalid virtual step size')
    params = list(model.parameters())
    if direction.ndim != 1 or direction.numel() != sum(p.numel() for p in params):
        raise ValueError('Gradient size mismatch')
    originals = [p.detach().clone() for p in params]
    model.eval()
    try:
        with torch.no_grad():
            before = float(loss_for(model, items, token))
            offset = 0
            for p in params:
                length = p.numel()
                p.add_(direction[offset:offset + length].reshape_as(p).to(p.dtype), alpha=-lr)
                offset += length
            after = float(loss_for(model, items, token))
    finally:
        with torch.no_grad():
            for p, value in zip(params, originals):
                p.copy_(value)
    return after - before


def summarize(rows: list[dict]) -> dict:
    """Descriptive statistics; repeated minibatches/roles are correlated."""
    summary = {}
    for previous in OLD_ROLES:
        matches = [row for row in rows if row['previous_role'] == previous]
        cs = [row['metric']['cosine'] for row in matches if row['metric']['cosine'] is not None]
        dots = [row['metric']['dot'] for row in matches]
        predicted = [row['metric']['predicted_sgd_old_loss_delta'] for row in matches]
        actuals = [row['actual_sgd_old_loss_delta'] for row in matches if row['actual_sgd_old_loss_delta'] is not None]
        summary[previous] = {'pairs': len(matches), 'mean_cosine': sum(cs)/len(cs) if cs else None,
                             'negative_dot_count': sum(v < 0 for v in dots),
                             'negative_dot_fraction': sum(v < 0 for v in dots)/len(dots),
                             'mean_predicted_delta': sum(predicted)/len(predicted),
                             'actual_probe_count': len(actuals),
                             'actual_positive_delta_count': sum(x > 0 for x in actuals),
                             'mean_actual_delta': sum(actuals)/len(actuals) if actuals else None}
    return summary


def run(frozen: dict, report_path: Path) -> dict:
    if report_path.exists():
        raise FileExistsError('Refusing to overwrite existing diagnostic report')
    verify_protocol(frozen)
    torch.set_num_threads(THREADS)
    started = time.monotonic()
    result = {}
    for seed in SOURCES_TO_TEST:
        old = old_pools(seed)
        model = load_model(SOURCES_TO_TEST[seed], 'cpu')
        model.eval()
        token = ByteTokenizer()
        rows = []
        for repeat in range(REPEATS):
            old_batches = {}
            old_grads = {}
            for ix, prior in enumerate(OLD_ROLES):
                fit, probe = paired_train_batches(old[prior], seed * 1000 + 71*repeat + ix)
                old_batches[prior] = probe
                _, old_grads[prior] = flat_gradient(model, fit, token)
            for new_role in NEW_ROLES:
                batch = new_batch(seed, repeat, new_role)
                _, new_grad = flat_gradient(model, batch, token)
                for prior in OLD_ROLES:
                    metric = gradient_pair(new_grad, old_grads[prior])
                    actual = (virtual_step_loss_change(model, new_grad, old_batches[prior], token)
                              if prior in PROBED_ROLES else None)
                    rows.append({'repeat': repeat, 'new_role': new_role,
                                 'previous_role': prior, 'metric': metric,
                                 'actual_sgd_old_loss_delta': actual})
        if digest(Path(SOURCES_TO_TEST[seed])) != frozen['sources'][str(seed)]['sha256']:
            raise RuntimeError('Checkpoint file mutated during diagnosis')
        result[str(seed)] = {'observations': rows, 'by_previous_role': summarize(rows)}
        print(seed, {role: {k: round(v, 4) if isinstance(v, float) else v for k, v in result[str(seed)]['by_previous_role'][role].items() if k in ('mean_cosine','negative_dot_fraction','mean_actual_delta')}
                     for role in PROBED_ROLES}, flush=True)
    report = {'version': VERSION, 'frozen_protocol_sha256': frozen['protocol_sha256'],
              'source_sha256': {str(seed): digest(Path(path)) for seed, path in SOURCES_TO_TEST.items()},
              'results': result, 'duration_seconds': round(time.monotonic()-started, 3),
              'status': 'training-only post-hoc gradient diagnosis; no validation/test, no checkpoint',
              'limitations': ['Local first-order SGD approximations at initial weights, not actual AdamW updates',
                              'One-step old-loss probes use a different minibatch from the gradient',
                              'Synthetic format tasks, two starting checkpoints, correlated role samples',
                              'Neither cross-entropy alignment nor one-step loss predicts sequence-level accuracy',
                              'Nonrandomized observational analysis; not a proof of forgetting mechanism']}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', help='Write frozen training-only diagnostic before scoring')
    parser.add_argument('--protocol', default='BENCHMARK_V0.15_PROTOCOL.json')
    parser.add_argument('--report', default='benchmarks/v0.15_gradient_diagnostic.json')
    args = parser.parse_args()
    if args.freeze:
        p = Path(args.freeze)
        if p.exists():
            raise FileExistsError(p)
        p.write_text(json.dumps(frozen_protocol(), indent=2) + '\n')
        print('Frozen', p, 'SHA256', frozen_protocol()['protocol_sha256'])
        return
    frozen = json.loads(Path(args.protocol).read_text())
    run(frozen, Path(args.report))


if __name__ == '__main__':
    main()
