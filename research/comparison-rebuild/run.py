"""Comparison rebuild with all-lesson protection (see agents/tasks/REBUILD.md)."""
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
PARENT = Path('output/imported/same-candidate.pt')
OUT = Path('output/comparison-rebuild')
PARENT_SHA = '7cebe66f4bba554386543add6908d1e276472049c90ebafa71685ef029ccbaf6'
PARENT_WSHA = '16df354987af7f9f6bcb605467b50b3c38e2a97c17b228da07f8988da3f317ae'
ORDER = ('engine', 'copy_symbol', 'copy_sequence', 'symbol',
         'position1', 'position2', 'position3', 'combine', 'same')
STAGE_QUOTAS = {
    'position1': {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 2,
                  'position2': 2, 'position3': 2, 'combine': 2, 'same': 4},
    'position2': {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 2,
                  'position1': 4, 'position3': 2, 'combine': 2, 'same': 2},
    'position3': {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 2,
                  'position1': 4, 'position2': 2, 'combine': 2, 'same': 2},
    'combine':   {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 2,
                  'position1': 2, 'position2': 2, 'position3': 2, 'same': 4},
    'same':      {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 2,
                  'position1': 2, 'position2': 2, 'position3': 2, 'combine': 2},
}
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
                         read_rows('symbol-reproduction.jsonl'), (), 'finite equality reproduction'),
        'combine': Lesson('combine', read_rows('combine-reproduction.jsonl'),
                          read_rows('combine-reproduction.jsonl'), (), 'finite Boolean reproduction'),
        'position1': Lesson('position1', r['position1'], v['position1'], (), 'first-position contrast'),
        'position2': Lesson('position2', r['position2'], v['position2'], (), 'second-position contrast'),
        'position3': Lesson('position3', r['position3'], v['position3'], (), 'third-position contrast'),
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


def required_metrics(name, score):
    """Flatten the required metric groups into name -> value."""
    values = {'accuracy': score['accuracy']}
    if name in ('engine', 'copy_symbol', 'copy_sequence', 'symbol',
                'position1', 'position2', 'position3', 'combine', 'same'):
        for label, counts in score.get('per_answer', {}).items():
            if 'total' in counts:
                values[f'class:{label}'] = counts['correct'] / counts['total']
    if name in ('position1', 'position2', 'position3'):
        for category, counts in score.get('position_contexts', {}).items():
            values[f'context:{category}'] = counts['correct'] / counts['total']
    if name == 'same':
        for category, counts in score.get('negative_positions', {}).items():
            values[f'neg:{category}'] = counts['correct'] / counts['total']
    return values


def boundary_gate(name, boundary_record, current_retention):
    floor = boundary_record['accuracy'] - .05 - 1e-9
    if current_retention['accuracy'] < floor:
        return False
    if name in ('engine', 'copy_symbol'):
        return all(v == 1.0 for v in required_metrics(name, current_retention).values())
    before = required_metrics(name, boundary_record)
    after = required_metrics(name, current_retention)
    for key, bval in before.items():
        if key in after and after[key] < bval - .05 - 1e-9:
            return False
    return True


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
    print(json.dumps({'score': 'legacy-same (reference only)', 'accuracy': legacy['accuracy']}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'baseline.json'
    if target.exists():
        raise ValueError('baseline exists; refusing to overwrite evidence')
    _save_json({'parent_sha256': PARENT_SHA, 'weights_sha256': PARENT_WSHA,
                'scores': scores, 'confirmation_opened': False}, target)
    failing = [n for n in ORDER if not qualifies(n, scores[n])]
    print(json.dumps({'failing_in_order': failing}))
    return scores


def stage_gate(target, current, previous, boundary, retention):
    ok = qualifies(target, current)
    for p in previous:
        if not boundary_gate(p.name, boundary[p.name], retention[p.name]):
            return False
    return ok


def train_stage(model, parent_path, lesson, previous, quota, boundary, seed, progress_path):
    parent = load_checkpoint(parent_path)
    inherited = weight_digest(model)
    protocol = {'mode': 'comparison_rebuild_public_only', 'parent_sha256': file_sha256(parent_path),
                'target': lesson.name, 'seed': seed, 'batch_size': 32, 'replay_slots': 16,
                'replay_quota': quota, 'learning_rate': .001, 'max_steps': 1000,
                'optimizer_reset': True, 'confirmation_opened': False}
    _save_json(protocol, progress_path.parent / f'{lesson.name}-protocol.json')
    optimizer, training, rng_state = fit_lesson(
        model, lesson, previous, max_steps=1000, seed=seed, progress_path=progress_path,
        balanced_answers=True, replay_slots=16, replay_quota=quota)
    current = score_operations(model, lesson.validation)
    retention = {p.name: score_operations(model, p.validation) for p in previous}
    passed = stage_gate(lesson.name, current, previous, boundary, retention)
    child = training_state(model=model, optimizer=optimizer,
                           step=parent['step'] + training['selected_step'],
                           data={'train_sha256': digest(lesson.train),
                                 'validation_sha256': digest(lesson.validation)},
                           training=protocol, best_val_loss=training['selected_validation_loss'])
    child['cpu_rng_state'] = rng_state
    child['foundation'] = {'lesson': lesson.name, 'parent_sha256': file_sha256(parent_path),
                           'development_pass': passed, 'public_validation_pass': passed,
                           'officially_accepted': False,
                           'initial_weights_sha256': inherited,
                           'final_weights_sha256': training['final_weights_sha256']}
    child_sha = atomic_torch_save(child, progress_path.parent / f'{lesson.name}-candidate.pt')
    return {'lesson': lesson.name, 'passed': passed, 'candidate_sha256': child_sha,
            'validation': current, 'retention': retention,
            'candidate_path': str(progress_path.parent / f'{lesson.name}-candidate.pt'),
            'training': training, 'boundary_before': dict(boundary)}


def rebuild(seed=20261114):
    if not (OUT / 'baseline.json').exists():
        raise ValueError('run --mode baseline first')
    boundary = json.loads((OUT / 'baseline.json').read_text())['scores'].copy()
    ls = lessons()
    parent_path = verified_parent()
    stage_results = []
    for target in ('position1', 'position2', 'position3', 'combine', 'same'):
        previous = [ls[n] for n in ORDER if n != target]
        quota = STAGE_QUOTAS[target]
        assert set(quota) == {p.name for p in previous}, f'quota mismatch for {target}: {set(quota)} vs {[p.name for p in previous]}'
        parent = load_checkpoint(parent_path)
        model = model_from_checkpoint(parent, torch.device('cpu'))
        result = train_stage(model, parent_path, ls[target], previous, quota,
                              boundary, seed + ORDER.index(target), OUT / f'{target}-progress.json')
        stage_results.append(result)
        print(json.dumps({'stage': target, 'passed': result['passed'],
                          'accuracy': result['validation']['accuracy']}), flush=True)
        if not result['passed']:
            break
        boundary[target] = result['validation']
        parent_path = OUT / f'{target}-candidate.pt'
    _save_json({'results': stage_results, 'confirmation_opened': False,
                'final_head': str(parent_path)}, OUT / 'rebuild-report.json')
    return stage_results


def arms(seeds=(80, 81, 82)):
    if not (OUT / 'rebuild-report.json').exists():
        raise ValueError('run rebuild first')
    results = json.loads((OUT / 'rebuild-report.json').read_text())['results']
    if not results or results[0]['lesson'] != 'position1' or not results[0]['passed']:
        raise ValueError('position1 did not pass in the rebuild; arms not authorized')
    base = json.loads((OUT / 'baseline.json').read_text())['scores']
    boundary = base
    ls = lessons()
    for arm in ('uniform16', 'targeted16'):
        for seed in seeds:
            previous = [ls[n] for n in ORDER if n != 'position1']
            quota = STAGE_QUOTAS['position1'] if arm == 'targeted16' else None
            parent = load_checkpoint(verified_parent())
            model = model_from_checkpoint(parent, torch.device('cpu'))
            root = OUT / f'arm-{arm}-{seed}'
            root.mkdir(parents=True, exist_ok=False)
            result = train_stage(model, verified_parent(), ls['position1'], previous,
                                 quota, boundary, seed, root / 'progress.json')
            results_custom = result
            _save_json({'arm': arm, 'seed': seed, 'result': results_custom,
                        'confirmation_opened': False}, root / 'arm-report.json')
            print(json.dumps({'arm': arm, 'seed': seed, 'passed': result['passed'],
                              'accuracy': result['validation']['accuracy']}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('baseline', 'rebuild', 'arms'), required=True)
    p.add_argument('--seed', type=int, default=20261114)
    args = p.parse_args()
    if args.mode == 'baseline':
        baseline()
    elif args.mode == 'rebuild':
        rebuild(args.seed)
    else:
        arms()


if __name__ == '__main__':
    raise SystemExit(main())
