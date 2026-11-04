"""V0.24 matched-input CPU probe of prefix symbol diversity; no promotion.

Two arms use the same seed, source weights, semantic/role examples,
leading-prefix *lengths*, replay examples, optimizer, and step budget.
Only the new-task prefix symbol varies (spaces alone vs spaces/underscores).
All heldout strings are exploratory, never eligible for checkpoint selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .copy_curriculum import make_splits
from .order_curriculum import NEW_SKILLS, QUESTIONS, evaluate, build_dataset
from .qa_data import QAExample, examples as qa_examples
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .position_probe_v023 import TRAIN_PAIRS, CROSS_PAIRS, SOURCE, SOURCE_SHA, BASE_FORM, old_sentinels

VERSION = 'mentra-v0.24b-prefix-surface-training-diagnostic-v1'
SEEDS = (2401, 2402, 2403)
ARMS = ('space_only', 'space_underscore')
STEPS, BATCH, LR, CLIP = 80, 16, 0.0001, 1.0
TRAIN_LENGTHS = (0, 1, 2, 3)
EVAL = (
    ('base', TRAIN_PAIRS, '', 0),
    ('spaces4', TRAIN_PAIRS, ' ', 4),
    ('spaces5', TRAIN_PAIRS, ' ', 5),
    ('underscores4', TRAIN_PAIRS, '_', 4),
    ('underscores5', TRAIN_PAIRS, '_', 5),
    ('tilde4', TRAIN_PAIRS, '~', 4),
    ('cross_spaces4', CROSS_PAIRS, ' ', 4),
    ('cross_underscores4', CROSS_PAIRS, '_', 4),
)


def hash_json(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cases(pairs, prefix):
    results = {skill: [] for skill in NEW_SKILLS}
    for pair in pairs:
        for v in (pair, (pair[1], pair[0], pair[3], pair[2])):
            sentence = prefix + BASE_FORM.format(a1=v[0], a2=v[1], b1=v[2], b2=v[3])
            for role, answer in zip(NEW_SKILLS, v):
                row = QAExample(sentence + '\n' + QUESTIONS[role], answer, role, sentence)
                if len((row.prompt + row.answer + '\n').encode('utf-8')) > 65:
                    raise ValueError('Oversized prompt and target')
                results[role].append(row)
    return results


def experiment_specs(seed):
    """A paired schedule: sample filler flag once, before selecting either arm."""
    schedule = []
    for step in range(1, STEPS + 1):
        slot = (step - 1) % 20
        rng = random.Random(seed * 65537 + step)
        if slot < 14:
            schedule.append(('new', [
                (rng.randrange(len(TRAIN_PAIRS)), rng.randrange(2),
                 rng.randrange(len(NEW_SKILLS)), rng.randrange(4), rng.randrange(2))
                for _ in range(BATCH)
            ]))
        elif slot < 17:
            schedule.append(('old_order', [(rng.randrange(4), rng.randrange(12)) for _ in range(BATCH)]))
        elif slot < 19:
            schedule.append(('old_qa', [(rng.randrange(2), rng.randrange(48)) for _ in range(BATCH)]))
        else:
            schedule.append(('copy', [rng.randrange(300) for _ in range(BATCH)]))
    return schedule


def make_batch(spec, arm, pools, token):
    kind, items = spec
    if kind == 'new':
        rows = []
        for pair_i, flip, role_i, len_i, underscore in items:
            pair = TRAIN_PAIRS[pair_i]
            v = pair if not flip else (pair[1], pair[0], pair[3], pair[2])
            filler = '_' if (arm == 'space_underscore' and underscore) else ' '
            row = cases((v,), filler * TRAIN_LENGTHS[len_i])[NEW_SKILLS[role_i]][0]
            rows.append(row)
    elif kind == 'old_order':
        rows = [pools['order'][NEW_SKILLS[i]][j] for i, j in items]
    elif kind == 'old_qa':
        pool = pools['qa']
        roles = tuple(pool)
        rows = [pool[roles[i]][j] for i, j in items]
    elif kind == 'copy':
        rows = [pools['copy'][i] for i in items]
    else:
        raise ValueError('Unrecognized batch')
    return qa_batch(rows, token, 'cpu')


def verify_splits():
    train_seen = set()
    for f in (' ', '_'):
        for n in TRAIN_LENGTHS:
            train_seen.update(row.sentence for row in cases(TRAIN_PAIRS, f * n)['first_who'])
    exposed = set()
    for label, pairs, f, n in EVAL:
        sentences = {row.sentence for row in cases(pairs, f * n)['first_who']}
        assert len(sentences) == 4, label
        if label != 'base' and sentences & train_seen:
            raise ValueError('Evaluation samples overlap training: ' + label)
        if label != 'base' and sentences & exposed:
            raise ValueError('Different eval labels overlap: ' + label)
        if label != 'base':
            exposed |= sentences
    # The output includes prior exposed base and shifted-space examples for reference.
    return True


def define_protocol():
    p = dict(version=VERSION, source=SOURCE, source_sha256=SOURCE_SHA,
             seeds=SEEDS, arms=ARMS, steps=STEPS, batch_size=BATCH, learning_rate=LR,
             optimizer='AdamW', gradient_clip=CLIP, cpu_threads=2,
             train_prefix_lengths=TRAIN_LENGTHS,
             paired_semantics='V0.23 two known-word pairs in both orientations',
             training_difference='space-only vs per-sample 50% space/50% underscore at identical prefix length; length-0 samples identical',
             eval_families=[(label, [list(x) for x in pairs], symbol, n) for label, pairs, symbol, n in EVAL],
             schedule_manifests={str(s): hash_json(experiment_specs(s)) for s in SEEDS},
             old_skill_policy='same V0.23 four old-skill batch pools; small sentinels, not a full retention gate',
             data_exposure='known training words and V0.23 base/shifted examples; new underscore/tilde forms still exploratory, not sealed independent final',
             source_code_v023_sha256=sha256_file(Path(__file__).with_name('position_probe_v023.py')),
             code_v024_sha256=sha256_file(__file__),
             no_checkpoint_selection=True, no_weights_saved=True, no_promotion=True,
             interpretation='post-hoc exploratory prefix symbol robustness; correlated observations and single source initialization')
    p['protocol_sha256'] = hash_json(p)
    return p


def verify_protocol(p):
    if hash_json(p) != hash_json(define_protocol()):
        raise ValueError('Frozen protocol differs from running code, schedule or source')
    if p['protocol_sha256'] != hash_json({k: v for k, v in p.items() if k != 'protocol_sha256'}):
        raise ValueError('Corrupt protocol self hash')
    if sha256_file(SOURCE) != SOURCE_SHA:
        raise ValueError('Source checkpoint was modified')
    verify_splits()


def scores(model, token):
    output = {}
    for label, pairs, f, n in EVAL:
        s = evaluate(model, cases(pairs, f * n), token)
        output[label] = {key: s[key]['correct'] for key in (*NEW_SKILLS, 'complete_sentences')}
    return output


def run(frozen, out):
    if out.exists():
        raise FileExistsError(out)
    verify_protocol(frozen)
    torch.set_num_threads(2)
    token = ByteTokenizer()
    qa = qa_examples(1327)
    copy = make_splits(202605)
    order, _ = build_dataset(910)
    pools = dict(order=order['train'], order_val=order['val'], qa=qa['train'], qa_val=qa['val'],
                 copy=copy['train'], copy_val=copy['val'])
    assert len(pools['copy']) >= 300
    assert all(len(pools['order'][r]) >= 12 for r in NEW_SKILLS)
    assert all(len(v) >= 48 for v in pools['qa'].values())
    initial = load_model(SOURCE, 'cpu')
    initial_metrics = scores(initial, token)
    initial_old = old_sentinels(initial, token, pools)
    result = {}
    start = time.monotonic()
    for seed in SEEDS:
        schedule = experiment_specs(seed)
        result[str(seed)] = {'schedule_sha256': hash_json(schedule)}
        for arm in ARMS:
            torch.manual_seed(seed)
            model = load_model(SOURCE, 'cpu')
            opt = torch.optim.AdamW(model.parameters(), lr=LR)
            for kind, items in schedule:
                x, y = make_batch((kind, items), arm, pools, token)
                model.train()
                _, loss = model(x, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                opt.step()
            result[str(seed)][arm] = {
                'steps': STEPS,
                'last_train_loss': float(loss.item()),
                'evaluations': scores(model, token),
                'old_sentinels': old_sentinels(model, token, pools),
            }
            print('V0.24', seed, arm,
                  'base', result[str(seed)][arm]['evaluations']['base']['complete_sentences'],
                  'space4', result[str(seed)][arm]['evaluations']['spaces4']['complete_sentences'],
                  'underscore4', result[str(seed)][arm]['evaluations']['underscores4']['complete_sentences'],
                  flush=True)
    if sha256_file(SOURCE) != SOURCE_SHA:
        raise RuntimeError('Source checkpoint changed during run')
    payload = dict(version=VERSION, protocol_sha256=frozen['protocol_sha256'],
                   source_sha256=SOURCE_SHA, seed_results=result,
                   initial_metrics=initial_metrics, initial_old_sentinels=initial_old,
                   elapsed_seconds=round(time.monotonic() - start, 3),
                   independent_final_examined=False, model_weights_saved=False,
                   model_promoted=False, caveat='Exploratory; no independent model source replication or complete old-skill gate')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return payload


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze', type=Path)
    mode.add_argument('--protocol', type=Path)
    ap.add_argument('--output', type=Path, default=Path('benchmarks/v0.24_prefix_surface.json'))
    args = ap.parse_args()
    if args.freeze:
        if args.freeze.exists():
            raise FileExistsError(args.freeze)
        verify_splits()
        args.freeze.write_text(json.dumps(define_protocol(), indent=2) + '\n', encoding='utf-8')
        print('FROZEN', define_protocol()['protocol_sha256'])
    else:
        print('DONE', run(json.loads(args.protocol.read_text(encoding='utf-8')), args.output)['elapsed_seconds'])


if __name__ == '__main__':
    main()
