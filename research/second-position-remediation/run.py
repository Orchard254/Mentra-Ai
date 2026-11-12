"""Bounded second-position remediation (see agents/tasks/POSITION2_REMEDIATION.md)."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from mentra.artifacts.checkpoints import atomic_torch_save, file_sha256, load_checkpoint, model_from_checkpoint, model_weight_sha256, training_state
from mentra.data.foundations import Lesson, Row, digest, oracle, scaffold_answer
from mentra.evaluation.operations import qualifies, score_operations
from mentra.training.lessons import fit_lesson, weight_digest
from mentra.training.trainer import _save_json

DATA = Path('datasets/academy/remediation')
PARENT = Path('output/first-position-remediation/position1-candidate.pt')
OUT = Path('output/second-position-remediation')
PARENT_SHA = 'c2acdbadc00da2fe6ab76e6eba36fbb0112009b30c021fbcb74bf6bd8ad93f84'
PARENT_WSHA = '24572cfd24e4e7c4e6d3522189e16d8889e83d04573f9d0abac6fd31a8467031'
ORDER = ('engine', 'copy_symbol', 'copy_sequence', 'symbol',
         'position1', 'position2', 'position3', 'combine', 'same')
QUOTAS = {'position2': {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 4, 'position1': 8}}
DISABLE_TRUST_MSG = 'reserved confirmation examples must never be loaded'


def fail_closed(path):
    if 'confirmation' in Path(path).name.lower():
        raise ValueError(DISABLE_TRUST_MSG)
    if not Path(path).exists():
        raise FileNotFoundError(f'missing: {path}')
    return Path(path)


def read_rows(name):
    fail_closed(DATA / name)
    return tuple(Row(**json.loads(line)) for line in (DATA / name).read_text().splitlines())


def lessons():
    r = {n: read_rows(f'{n}-train.jsonl') for n in
         ('engine', 'copy_symbol', 'copy_sequence', 'position1', 'position2', 'position3', 'same')}
    v = {n: read_rows(f'{n}-validation.jsonl') for n in r}
    out = {
        'engine': Lesson('engine', r['engine'], v['engine'], (), 'finite mapping reproduction'),
        'copy_symbol': Lesson('copy_symbol', r['copy_symbol'], v['copy_symbol'], (), 'seen-symbol reproduction'),
        'copy_sequence': Lesson('copy_sequence', r['copy_sequence'], v['copy_sequence'], (), 'unseen length 2/3 copies'),
        'symbol': Lesson('symbol', read_rows('symbol-reproduction.jsonl'),
                         read_rows('symbol-reproduction.jsonl'), (), 'finite one-character equality reproduction'),
        'combine': Lesson('combine', read_rows('combine-reproduction.jsonl'),
                          read_rows('combine-reproduction.jsonl'), (), 'finite Boolean reproduction'),
        'position1': Lesson('position1', r['position1'], v['position1'], (), 'first-position contrast comparison'),
        'position2': Lesson('position2', r['position2'], v['position2'], (), 'middle-position contrast comparison'),
        'position3': Lesson('position3', r['position3'], v['position3'], (), 'last-position contrast comparison'),
        'same': Lesson('same', r['same'], v['same'], (), 'fresh three-symbol hard negatives'),
    }
    for n, ls in out.items():
        for split in (ls.train, ls.validation):
            for x in split:
                answer = oracle(x.prompt) if x.prompt.startswith(('COPY ', 'START=', 'MAP ')) \
                    else scaffold_answer(x.prompt)
                if answer != x.answer:
                    raise ValueError(f'{n}: label oracle mismatch in {x.prompt!r}')
    return out


def verified_parent():
    fail_closed(PARENT)
    if file_sha256(PARENT) != PARENT_SHA:
        raise ValueError('parent file hash mismatch')
    model = model_from_checkpoint(load_checkpoint(PARENT), torch.device('cpu'))
    if model_weight_sha256(model) != PARENT_WSHA:
        raise ValueError('parent weight fingerprint mismatch')
    return PARENT


def baseline():
    verified_parent()
    model = model_from_checkpoint(load_checkpoint(PARENT), torch.device('cpu'))
    ls = lessons()
    scores = {}
    for name in ORDER:
        scores[name] = score_operations(model, ls[name].validation)
        s = scores[name]
        print(json.dumps({'score': name, 'accuracy': s['accuracy'],
                          'qualifies': qualifies(name, s)}), flush=True)
    legacy = score_operations(model, read_rows('legacy-same-validation.jsonl'))
    scores['legacy_same'] = legacy
    print(json.dumps({'score': 'legacy-same (reference only)', 'accuracy': legacy['accuracy'],
                      'neg': legacy['negative_positions']}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'baseline.json'
    if target.exists():
        raise ValueError('baseline.json exists; refusing to overwrite evidence')
    _save_json({'parent_sha256': PARENT_SHA, 'weights_sha256': PARENT_WSHA,
                'scores': scores, 'confirmation_opened': False}, target)
    failing = [n for n in ORDER if not qualifies(n, scores[n])]
    print(json.dumps({'failing_in_order': failing, 'earliest': failing[0] if failing else None}))
    return scores


def trend_check(boundary, previous, retention):
    return all(qualifies(p.name, retention[p.name]) and
               retention[p.name]['accuracy'] >= boundary[p.name] - .05 - 1e-9
               for p in previous)


def remediate(seed=20261113):
    if not (OUT / 'baseline.json').exists():
        raise ValueError('run baseline first')
    base = json.loads((OUT / 'baseline.json').read_text())['scores']
    boundary = {n: base[n]['accuracy'] for n in ORDER}
    failing = [n for n in ORDER if not qualifies(n, base[n])]
    if not failing or failing[0] != 'position2':
        raise ValueError(f'expected earliest failing = position2, got {failing!r}; aborting per frozen protocol')
    ls = lessons()
    lesson = ls['position2']
    previous = [ls[n] for n in ORDER[:ORDER.index('position2')]]
    quota = QUOTAS['position2']
    assert set(quota) == {p.name for p in previous}, 'quota keys mismatch previous lessons'
    parent = load_checkpoint(verified_parent())
    model = model_from_checkpoint(parent, torch.device('cpu'))
    inherited = weight_digest(model)
    protocol = {'mode': 'bounded_remediation_public_only', 'parent_sha256': PARENT_SHA,
                'weights_sha256': PARENT_WSHA, 'target': 'position2', 'seed': seed,
                'batch_size': 32, 'replay_slots': 16, 'replay_quota': quota,
                'learning_rate': .001, 'max_steps': 1000, 'optimizer_reset': True,
                'confirmation_opened': False}
    _save_json(protocol, OUT / 'remediation-protocol.json')
    optimizer, training, rng_state = fit_lesson(
        model, lesson, previous, max_steps=1000, seed=seed,
        progress_path=OUT / 'position2-progress.json',
        balanced_answers=True, replay_slots=16, replay_quota=quota)
    current = score_operations(model, lesson.validation)
    retention = {p.name: score_operations(model, p.validation) for p in previous}
    passed = qualifies('position2', current) and trend_check(boundary, previous, retention)
    child = training_state(model=model, optimizer=optimizer,
                           step=parent['step'] + training['selected_step'],
                           data={'train_sha256': digest(lesson.train),
                                 'validation_sha256': digest(lesson.validation)},
                           training=protocol, best_val_loss=training['selected_validation_loss'])
    child['cpu_rng_state'] = rng_state
    child['foundation'] = {'lesson': 'position2', 'parent_sha256': PARENT_SHA,
                           'development_pass': passed, 'public_validation_pass': passed,
                           'officially_accepted': False,
                           'initial_weights_sha256': inherited,
                           'final_weights_sha256': training['final_weights_sha256']}
    child_sha = atomic_torch_save(child, OUT / 'position2-candidate.pt')
    record = {'target': 'position2', 'passed': passed, 'parent_sha256': PARENT_SHA,
              'candidate_sha256': child_sha, 'validation': current, 'retention': retention,
              'training': training, 'boundary_baseline': {k: boundary[k] for k in ORDER}}
    _save_json({'protocol': protocol, 'result': record, 'confirmation_opened': False},
               OUT / 'remediation-report.json')
    print(json.dumps({'target': 'position2', 'passed': passed, 'accuracy': current['accuracy'],
                      'candidate_sha256': child_sha}), flush=True)
    return record


def continuation(seeds=(80, 81, 82)):
    base = json.loads((OUT / 'remediation-report.json').read_text())['result']
    if not base['passed']:
        raise ValueError('remediation did not pass; continuation arms not authorized')
    ls = lessons()
    lesson = ls['position2']
    boundary = json.loads((OUT / 'baseline.json').read_text())['scores']
    boundary = {n: boundary[n]['accuracy'] for n in ORDER}
    previous = [ls[n] for n in ORDER[:ORDER.index('position2')]]
    results = []
    for arm in ('uniform16', 'targeted16'):
        for seed in seeds:
            parent = load_checkpoint(verified_parent())
            model = model_from_checkpoint(parent, torch.device('cpu'))
            quota = None if arm == 'uniform16' else QUOTAS['position2']
            root = OUT / f'continuation-{arm}-{seed}'
            root.mkdir(parents=True, exist_ok=False)
            optimizer, training, rng_state = fit_lesson(
                model, lesson, previous, max_steps=1000, seed=seed,
                progress_path=root / 'progress.json',
                balanced_answers=True, replay_slots=16, replay_quota=quota)
            current = score_operations(model, lesson.validation)
            retention = {p.name: score_operations(model, p.validation) for p in previous}
            passed = qualifies('position2', current) and trend_check(boundary, previous, retention)
            child = training_state(model=model, optimizer=optimizer,
                                   step=parent['step'] + training['selected_step'],
                                   data={'train_sha256': digest(lesson.train),
                                         'validation_sha256': digest(lesson.validation)},
                                   training={'mode': 'continuation_arm', 'arm': arm, 'seed': seed,
                                             'parent_sha256': PARENT_SHA},
                                   best_val_loss=training['selected_validation_loss'])
            child['cpu_rng_state'] = rng_state
            child['foundation'] = {'lesson': 'position2', 'parent_sha256': PARENT_SHA,
                                   'public_validation_pass': passed, 'officially_accepted': False,
                                   'initial_weights_sha256': training['initial_weights_sha256'],
                                   'final_weights_sha256': training['final_weights_sha256']}
            child_sha = atomic_torch_save(child, root / 'position2-candidate.pt')
            results.append({'arm': arm, 'seed': seed, 'public_validation_pass': passed,
                            'accuracy': current['accuracy'],
                            'retention': {k: v['accuracy'] for k, v in retention.items()},
                            'candidate_sha256': child_sha, 'training': training})
            print(json.dumps({'arm': arm, 'seed': seed, 'passed': passed,
                              'accuracy': current['accuracy']}), flush=True)
    _save_json({'target': 'position2', 'seeds': seeds, 'arms': results, 'confirmation_opened': False},
               OUT / 'continuation-report.json')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('baseline', 'remediate', 'continuation'), required=True)
    p.add_argument('--seed', type=int, default=20261113)
    args = p.parse_args()
    if args.mode == 'baseline':
        baseline()
    elif args.mode == 'remediate':
        remediate(args.seed)
    else:
        continuation()


if __name__ == '__main__':
    raise SystemExit(main())
