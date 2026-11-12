"""Bounded first-position remediation (see agents/tasks/REMEDIATION.md)."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from mentra.artifacts.checkpoints import atomic_torch_save, file_sha256, load_checkpoint, model_from_checkpoint, training_state
from mentra.data.foundations import Lesson, Row, digest, scaffold_answer
from mentra.evaluation.operations import qualifies, score_operations
from mentra.training.lessons import fit_lesson, weight_digest
from mentra.training.trainer import _save_json

DATA = Path('datasets/academy/remediation')
PARENT = Path('output/imported/same-candidate.pt')
OUT = Path('output/first-position-remediation')
PARENT_SHA = '7cebe66f4bba554386543add6908d1e276472049c90ebafa71685ef029ccbaf6'
PARENT_WSHA = '16df354987af7f9f6bcb605467b50b3c38e2a97c17b228da07f8988da3f317ae'
DISABLE_TRUST_MSG = 'reserved confirmation examples must never be loaded'
ORDER = ('engine', 'copy_symbol', 'copy_sequence', 'symbol',
         'position1', 'position2', 'position3', 'combine', 'same')
QUOTAS = {'position1': {'engine': 2, 'copy_symbol': 2, 'copy_sequence': 6, 'symbol': 6},
          'position2': {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 4, 'position1': 8},
          'position3': {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 2, 'position1': 4, 'position2': 6},
          'combine': {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 2,
                      'position1': 2, 'position2': 4, 'position3': 4},
          'same': {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 2,
                   'position1': 2, 'position2': 4, 'position3': 2, 'combine': 2},
          'symbol': {'engine': 4, 'copy_symbol': 4, 'copy_sequence': 8},
          'copy_sequence': {'engine': 8, 'copy_symbol': 8},
          'engine': {}, 'copy_symbol': {'engine': 16}}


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
    symbol = read_rows('symbol-reproduction.jsonl')
    combine = read_rows('combine-reproduction.jsonl')
    out = {
        'engine': Lesson('engine', r['engine'], v['engine'], (), 'finite mapping reproduction'),
        'copy_symbol': Lesson('copy_symbol', r['copy_symbol'], v['copy_symbol'], (), 'seen-symbol reproduction'),
        'copy_sequence': Lesson('copy_sequence', r['copy_sequence'], v['copy_sequence'], (), 'unseen length 2/3 copies'),
        'symbol': Lesson('symbol', symbol, symbol, (), 'finite one-character equality reproduction'),
        'combine': Lesson('combine', combine, combine, (), 'finite Boolean reproduction'),
        'position1': Lesson('position1', r['position1'], v['position1'], (), 'first-position contrast comparison'),
        'position2': Lesson('position2', r['position2'], v['position2'], (), 'middle-position contrast comparison'),
        'position3': Lesson('position3', r['position3'], v['position3'], (), 'last-position contrast comparison'),
        'same': Lesson('same', r['same'], v['same'], (), 'fresh three-symbol hard negatives'),
    }
    from mentra.data.foundations import oracle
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
        raise ValueError('restored checkpoint file hash mismatch')
    parent = load_checkpoint(PARENT)
    from mentra.artifacts.checkpoints import model_weight_sha256
    model = model_from_checkpoint(parent, torch.device('cpu'))
    if model_weight_sha256(model) != PARENT_WSHA:
        raise ValueError('restored checkpoint weight fingerprint mismatch')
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
                          'per_answer': {k: f"{v['correct']}/{v['total']}" for k, v in s['per_answer'].items()},
                          'qualifies': qualifies(name, s)}), flush=True)
    legacy = score_operations(model, read_rows('legacy-same-validation.jsonl'))
    scores['legacy_same'] = legacy
    print(json.dumps({'score': 'legacy-same (historical reference only)', 'accuracy': legacy['accuracy'],
                      'neg': legacy['negative_positions']}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'baseline.json'
    if target.exists():
        raise ValueError('baseline.json exists; refusing to overwrite evidence')
    _save_json({'parent_sha256': PARENT_SHA, 'weights_sha256': PARENT_WSHA,
                'scores': scores, 'confirmation_opened': False}, target)
    print(json.dumps({'baseline_written': str(target)}))
    failing = [n for n in ORDER if not qualifies(n, scores[n])]
    print(json.dumps({'failing_in_order': failing,
                      'earliest': failing[0] if failing else None}))
    return scores


def trend_check(boundary, previous, retention):
    return all(qualifies(p.name, retention[p.name]) and
               retention[p.name]['accuracy'] >= boundary[p.name] - .05 - 1e-9
               for p in previous)


def remediate(seed=20261112):
    if not (OUT / 'baseline.json').exists():
        raise ValueError('run baseline first; refusing measurement-driven training')
    base = json.loads((OUT / 'baseline.json').read_text())['scores']
    boundary = {n: base[n]['accuracy'] for n in ORDER}
    failing = [n for n in ORDER if not qualifies(n, base[n])]
    if not failing:
        raise ValueError('no failing prerequisite; remediation undefined — report and stop')
    target = failing[0]
    ls = lessons()
    lesson = ls[target]
    previous = [ls[n] for n in ORDER[:ORDER.index(target)]]
    quota = QUOTAS[target]
    if set(quota) != {p.name for p in previous} and quota:
        raise ValueError('quota keys do not match previous lessons')
    quota_arg = quota if quota else None
    parent = load_checkpoint(verified_parent())
    model = model_from_checkpoint(parent, torch.device('cpu'))
    inherited = weight_digest(model)
    protocol = {'mode': 'bounded_remediation_public_only', 'parent_sha256': PARENT_SHA,
                'weights_sha256': PARENT_WSHA, 'target': target, 'seed': seed,
                'batch_size': 32, 'replay_slots': 16, 'replay_quota': quota_arg,
                'learning_rate': .001, 'max_steps': 1000, 'optimizer_reset': True,
                'confirmation_opened': False}
    _save_json(protocol, OUT / 'remediation-protocol.json')
    optimizer, training, rng_state = fit_lesson(
        model, lesson, previous, max_steps=1000, seed=seed,
        progress_path=OUT / f'{target}-progress.json',
        balanced_answers=True, replay_slots=16, replay_quota=quota_arg)
    current = score_operations(model, lesson.validation)
    retention = {p.name: score_operations(model, p.validation) for p in previous}
    passed = qualifies(target, current) and trend_check(boundary, previous, retention)
    child = training_state(model=model, optimizer=optimizer,
                           step=parent['step'] + training['selected_step'],
                           data={'train_sha256': digest(lesson.train),
                                 'validation_sha256': digest(lesson.validation)},
                           training=protocol, best_val_loss=training['selected_validation_loss'])
    child['cpu_rng_state'] = rng_state
    child['foundation'] = {'lesson': target, 'parent_sha256': PARENT_SHA,
                           'development_pass': passed, 'public_validation_pass': passed,
                           'officially_accepted': False,
                           'initial_weights_sha256': inherited,
                           'final_weights_sha256': training['final_weights_sha256']}
    child_sha = atomic_torch_save(child, OUT / f'{target}-candidate.pt')
    record = {'target': target, 'passed': passed, 'parent_sha256': PARENT_SHA,
              'candidate_sha256': child_sha, 'validation': current, 'retention': retention,
              'training': training, 'boundary_baseline': {k: boundary[k] for k in ORDER}}
    _save_json({'protocol': protocol, 'result': record, 'confirmation_opened': False},
               OUT / 'remediation-report.json')
    print(json.dumps({'target': target, 'passed': passed, 'accuracy': current['accuracy'],
                      'candidate_sha256': child_sha}), flush=True)
    return record


def continuation(target, seeds=(80, 81, 82)):
    base = json.loads((OUT / 'remediation-report.json').read_text())['result']
    if not base['passed']:
        raise ValueError('remediation target did not pass; continuation arms are not authorized')
    ls = lessons()
    lesson = ls[target]
    boundary = json.loads((OUT / 'baseline.json').read_text())['scores']
    boundary = {n: boundary[n]['accuracy'] for n in ORDER}
    arms, results = ('uniform16', 'targeted16'), []
    for arm in arms:
        for i, seed in enumerate(seeds):
            parent = load_checkpoint(verified_parent())
            model = model_from_checkpoint(parent, torch.device('cpu'))
            previous = [ls[n] for n in ORDER[:ORDER.index(target)]]
            quota = None if arm == 'uniform16' else QUOTAS[target]
            root = OUT / f'continuation-{arm}-{seed}'
            root.mkdir(parents=True, exist_ok=False)
            optimizer, training, rng_state = fit_lesson(
                model, lesson, previous, max_steps=1000, seed=seed,
                progress_path=root / 'progress.json',
                balanced_answers=True, replay_slots=16, replay_quota=quota)
            current = score_operations(model, lesson.validation)
            retention = {p.name: score_operations(model, p.validation) for p in previous}
            passed = qualifies(target, current) and trend_check(boundary, previous, retention)
            child = training_state(model=model, optimizer=optimizer,
                                   step=parent['step'] + training['selected_step'],
                                   data={'train_sha256': digest(lesson.train),
                                         'validation_sha256': digest(lesson.validation)},
                                   training={'mode': 'continuation_arm', 'arm': arm, 'seed': seed,
                                             'parent_sha256': PARENT_SHA},
                                   best_val_loss=training['selected_validation_loss'])
            child['cpu_rng_state'] = rng_state
            child['foundation'] = {'lesson': target, 'parent_sha256': PARENT_SHA,
                                   'public_validation_pass': passed, 'officially_accepted': False,
                                   'initial_weights_sha256': training['initial_weights_sha256'],
                                   'final_weights_sha256': training['final_weights_sha256']}
            child_sha = atomic_torch_save(child, root / f'{target}-candidate.pt')
            results.append({'arm': arm, 'seed': seed, 'public_validation_pass': passed,
                            'accuracy': current['accuracy'], 'retention':
                            {k: v['accuracy'] for k, v in retention.items()},
                            'candidate_sha256': child_sha, 'training': training})
            print(json.dumps({'arm': arm, 'seed': seed, 'passed': passed,
                              'accuracy': current['accuracy']}), flush=True)
    _save_json({'target': target, 'seeds': seeds, 'arms': results, 'confirmation_opened': False},
               OUT / 'continuation-report.json')
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('baseline', 'remediate', 'continuation'), required=True)
    p.add_argument('--seed', type=int, default=20261112)
    args = p.parse_args()
    if args.mode == 'baseline':
        baseline()
    elif args.mode == 'remediate':
        remediate(args.seed)
    else:
        base = json.loads((OUT / 'remediation-report.json').read_text())['result']
        continuation(base['target'])


if __name__ == '__main__':
    raise SystemExit(main())
