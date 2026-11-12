"""Operation-routing lesson on conflicting comparison pairs.

Frozen protocol: agents/tasks/ROUTING.md
Design basis: research/comparison-design-review/DESIGN_REVIEW_2.md

Reads only the committed public data, trains one bounded lesson from the
verified preserved parent, applies the frozen gate, and reports honestly.
The reserved confirmation set is never opened.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from mentra.artifacts.checkpoints import atomic_torch_save, file_sha256, load_checkpoint, model_from_checkpoint, model_weight_sha256, training_state
from mentra.data.foundations import Lesson, Row, digest, routing_rows, scaffold_answer
from mentra.evaluation.operations import qualifies, required_metric_values, score_operations
from mentra.training.lessons import fit_lesson, weight_digest
from mentra.training.trainer import _save_json

DATA = Path('datasets/academy/remediation')
PARENT = Path('output/imported/same-candidate.pt')
OUT = Path('output/comparison-routing')
PARENT_SHA = '7cebe66f4bba554386543add6908d1e276472049c90ebafa71685ef029ccbaf6'
PARENT_WSHA = '16df354987af7f9f6bcb605467b50b3c38e2a97c17b228da07f8988da3f317ae'
PRIOR = ('engine', 'copy_symbol', 'copy_sequence', 'symbol',
         'same', 'position1', 'position2', 'position3', 'combine')
REPLAY_QUOTA = {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 2,
                'same': 2, 'position1': 2, 'position2': 2, 'position3': 2, 'combine': 2}
VARIANTS = {
    'routing1': {'replay_slots': 16, 'quota': REPLAY_QUOTA, 'max_steps': 1000,
                 'check_interval': 100, 'folder': ''},
    'routing2': {'replay_slots': 24,
                 'quota': {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 2,
                           'same': 4, 'position1': 4, 'position2': 4, 'position3': 4, 'combine': 2},
                 'max_steps': 500, 'check_interval': 25, 'folder': 'v2'},
    'routing3': {'replay_slots': 24,
                 'quota': {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 2,
                           'same': 4, 'position1': 4, 'position2': 4, 'position3': 4, 'combine': 2},
                 'max_steps': 1000, 'check_interval': 10, 'folder': 'v3'},
    'routing4': {'replay_slots': 24,
                 'quota': {'engine': 1, 'copy_symbol': 1, 'copy_sequence': 2, 'symbol': 2,
                           'same': 4, 'position1': 4, 'position2': 4, 'position3': 4, 'combine': 2},
                 'max_steps': 1000, 'check_interval': 5, 'folder': 'v4'},
}
SEEDS = (80, 81, 82)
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
    out = {
        'engine': Lesson('engine', read_rows('engine-train.jsonl'),
                         read_rows('engine-validation.jsonl'), (), 'finite mapping reproduction'),
        'copy_symbol': Lesson('copy_symbol', read_rows('copy_symbol-train.jsonl'),
                              read_rows('copy_symbol-validation.jsonl'), (), 'seen-symbol reproduction'),
        'copy_sequence': Lesson('copy_sequence', read_rows('copy_sequence-train.jsonl'),
                                read_rows('copy_sequence-validation.jsonl'), (), 'unseen length 2/3 copies'),
        'symbol': Lesson('symbol', read_rows('symbol-reproduction.jsonl'),
                         read_rows('symbol-reproduction.jsonl'), (), 'finite equality reproduction'),
        'combine': Lesson('combine', read_rows('combine-reproduction.jsonl'),
                          read_rows('combine-reproduction.jsonl'), (), 'finite Boolean reproduction'),
    }
    for name in ('same', 'position1', 'position2', 'position3'):
        out[name] = Lesson(name, read_rows(f'{name}-train.jsonl'),
                           read_rows(f'{name}-validation.jsonl'), (), f'{name} public split')
    for lesson in out.values():
        for split in (lesson.train, lesson.validation):
            for row in split:
                answer = scaffold_answer(row.prompt) if row.prompt.startswith(('SAME ', 'POS')) else None
                if answer is not None and answer != row.answer:
                    raise ValueError(f'{lesson.name}: label mismatch in {row.prompt!r}')
    return out


def routing_lesson(ls):
    """Build the routing lesson from the committed public splits."""
    same = ls['same']
    positions = (ls['position1'], ls['position2'], ls['position3'])
    train_rows, train_groups = routing_rows(same.train,
                                            [row for lesson in positions for row in lesson.train])
    valid_rows, valid_groups = routing_rows(same.validation,
                                            [row for lesson in positions for row in lesson.validation])
    train_pairs = {tuple(row.prompt[:-1].split()[1:]) for row in train_rows}
    valid_pairs = {tuple(row.prompt[:-1].split()[1:]) for row in valid_rows}
    if train_pairs & valid_pairs:
        raise ValueError('routing validation pairs leaked into training')
    for groups in (train_groups, valid_groups):
        for group in groups:
            if len(group) != 2 or {row.answer for row in group} != {'0', '1'}:
                raise ValueError('routing group must hold one 0 and one 1')
    lesson = Lesson('routing', train_rows, valid_rows, (),
                    'operation routing on conflicting operand pairs')
    return lesson, train_groups, valid_groups


def verified_parent():
    fail_closed(PARENT)
    if file_sha256(PARENT) != PARENT_SHA:
        raise ValueError('parent file hash mismatch')
    model = model_from_checkpoint(load_checkpoint(PARENT), torch.device('cpu'))
    if model_weight_sha256(model) != PARENT_WSHA:
        raise ValueError('parent weight fingerprint mismatch')
    return PARENT


def boundary_gate(name, boundary, current):
    """Every required metric may fall by at most 0.05 from its boundary."""
    before = required_metric_values(name, boundary)
    after = required_metric_values(name, current)
    failing = []
    for key, value in before.items():
        if key not in after:
            failing.append(f'{name}.{key}:missing')
        elif after[key] < value - .05 - 1e-9:
            failing.append(f'{name}.{key}:{after[key]:.4f}<{value:.4f}')
    if name in ('engine', 'copy_symbol'):
        for key, value in after.items():
            if value != 1.0:
                failing.append(f'{name}.{key}:{value:.4f}!=1.0')
    return failing


def group_accuracy(model, groups):
    """Fraction of groups where BOTH members are answered correctly."""
    complete = 0
    for group in groups:
        score = score_operations(model, list(group))
        if score['correct'] == len(group):
            complete += 1
    return complete / len(groups)


def routing_gate(model, lesson, valid_groups):
    score = score_operations(model, lesson.validation)
    per_class = {label: counts['correct'] / counts['total']
                 for label, counts in score.get('per_answer', {}).items() if counts.get('total')}
    complete = group_accuracy(model, valid_groups)
    failing = []
    if complete < .95:
        failing.append(f'routing.groups:{complete:.4f}<0.9500')
    if score['accuracy'] < .95:
        failing.append(f'routing.accuracy:{score["accuracy"]:.4f}<0.9500')
    for label, value in per_class.items():
        if value < .95:
            failing.append(f'routing.class:{label}:{value:.4f}<0.9500')
    return score, complete, per_class, failing


def stage_gate(model, lesson, valid_groups, previous, boundary):
    score, complete, per_class, failing = routing_gate(model, lesson, valid_groups)
    for name in PRIOR:
        if name not in boundary:
            continue
        current = score_operations(model, previous[name].validation)
        failing.extend(boundary_gate(name, boundary[name], current))
    for name in ('position1', 'position2', 'position3'):
        if not qualifies(name, score_operations(model, previous[name].validation)):
            failing.append(f'{name}:does_not_qualify')
    return score, complete, per_class, failing


def baseline(ls, lesson):
    verified_parent()
    model = model_from_checkpoint(load_checkpoint(PARENT), torch.device('cpu'))
    boundary = {}
    for name in PRIOR:
        score = score_operations(model, ls[name].validation)
        boundary[name] = score
        print(json.dumps({'score': name, 'accuracy': score['accuracy'],
                          'qualifies': qualifies(name, score)}), flush=True)
    score = score_operations(model, lesson.validation)
    print(json.dumps({'score': 'routing (held-out groups)', 'accuracy': score['accuracy']}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'baseline.json'
    if target.exists():
        raise ValueError('baseline exists; refusing to overwrite evidence')
    _save_json({'parent_sha256': PARENT_SHA, 'weights_sha256': PARENT_WSHA,
                'boundary': boundary, 'routing_baseline': score,
                'confirmation_opened': False}, target)
    return boundary


def train(ls, lesson, train_groups, valid_groups, boundary, seed, root, variant):
    parent_path = verified_parent()
    parent = load_checkpoint(parent_path)
    model = model_from_checkpoint(parent, torch.device('cpu'))
    inherited = weight_digest(model)
    previous = [ls[name] for name in PRIOR]
    protocol = {'mode': 'operation_routing_public_only', 'variant': variant['folder'] or 'routing1',
                'parent_sha256': file_sha256(parent_path),
                'weights_sha256': inherited, 'target': 'routing', 'seed': seed,
                'batch_size': 32, 'replay_slots': variant['replay_slots'],
                'replay_quota': variant['quota'],
                'learning_rate': .001, 'max_steps': variant['max_steps'],
                'check_interval': variant['check_interval'], 'optimizer_reset': True,
                'confirmation_opened': False}
    root.mkdir(parents=True, exist_ok=True)
    _save_json(protocol, root / 'protocol.json')
    optimizer, training, rng_state = fit_lesson(
        model, lesson, previous, max_steps=variant['max_steps'], seed=seed,
        progress_path=root / 'progress.json', balanced_answers=True,
        replay_slots=variant['replay_slots'], replay_quota=variant['quota'],
        new_groups=train_groups, check_interval=variant['check_interval'])
    score, complete, per_class, failing = stage_gate(model, lesson, valid_groups, ls, boundary)
    retention = {name: score_operations(model, ls[name].validation) for name in PRIOR}
    passed = not failing
    child = training_state(model=model, optimizer=optimizer,
                           step=parent['step'] + training['selected_step'],
                           data={'train_sha256': digest(lesson.train),
                                 'validation_sha256': digest(lesson.validation)},
                           training=protocol, best_val_loss=training['selected_validation_loss'])
    child['cpu_rng_state'] = rng_state
    child['foundation'] = {'lesson': 'routing', 'parent_sha256': file_sha256(parent_path),
                           'development_pass': passed, 'public_validation_pass': passed,
                           'officially_accepted': False,
                           'initial_weights_sha256': inherited,
                           'final_weights_sha256': training['final_weights_sha256']}
    candidate = root / 'candidate.pt'
    candidate_sha = atomic_torch_save(child, candidate)
    result = {'seed': seed, 'passed': passed, 'failing': failing,
              'routing_accuracy': score['accuracy'], 'routing_group_accuracy': complete,
              'routing_per_class': per_class, 'retention': retention,
              'candidate_sha256': candidate_sha, 'candidate_path': str(candidate),
              'training': {k: v for k, v in training.items() if k != 'history'},
              'selected_step': training['selected_step'],
              'history': training['history'], 'confirmation_opened': False}
    _save_json(result, root / 'report.json')
    print(json.dumps({'seed': seed, 'passed': passed, 'routing': score['accuracy'],
                      'groups': complete, 'failing': failing[:6]}), flush=True)
    return result


def verify(ls, lesson, valid_groups, boundary, seed, root, variant):
    """Recompute the frozen gate from the saved candidate (read-only)."""
    candidate = fail_closed(root / 'candidate.pt')
    parent = load_checkpoint(candidate)
    model = model_from_checkpoint(parent, torch.device('cpu'))
    fingerprint = weight_digest(model)
    internal = parent['foundation']['final_weights_sha256']
    if fingerprint != internal:
        raise ValueError('candidate weight fingerprint mismatch')
    if parent['foundation']['parent_sha256'] != PARENT_SHA:
        raise ValueError('candidate parent hash mismatch')
    score, complete, per_class, failing = stage_gate(model, lesson, valid_groups, ls, boundary)
    retention = {name: score_operations(model, ls[name].validation) for name in PRIOR}
    report = {'seed': seed, 'variant': variant['folder'] or 'routing1',
              'candidate_sha256': file_sha256(candidate),
              'final_weights_sha256': fingerprint,
              'weight_fingerprint_match': fingerprint == internal,
              'routing_accuracy': score['accuracy'], 'routing_group_accuracy': complete,
              'routing_per_class': per_class, 'failing': failing,
              'passed': not failing, 'retention': retention,
              'confirmation_opened': False}
    _save_json(report, root / 'verification.json')
    print(json.dumps({'seed': seed, 'passed': report['passed'],
                      'routing': score['accuracy'], 'groups': complete,
                      'failing': failing}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('baseline', 'run', 'arms', 'verify'), required=True)
    parser.add_argument('--variant', choices=tuple(VARIANTS), default='routing1')
    parser.add_argument('--seed', type=int, default=20261112)
    parser.add_argument('--seeds', default=','.join(str(s) for s in SEEDS),
                        help='comma separated seeds for the arms mode')
    args = parser.parse_args()
    variant = VARIANTS[args.variant]
    root_out = OUT / variant['folder'] if variant['folder'] else OUT
    ls = lessons()
    lesson, train_groups, valid_groups = routing_lesson(ls)
    print(json.dumps({'routing_train_rows': len(lesson.train), 'routing_train_groups': len(train_groups),
                      'routing_validation_rows': len(lesson.validation),
                      'routing_validation_groups': len(valid_groups)}), flush=True)
    if args.mode == 'baseline':
        baseline(ls, lesson)
        return 0
    baseline_path = OUT / 'baseline.json'
    if not baseline_path.exists():
        raise ValueError('run --mode baseline first')
    boundary = json.loads(baseline_path.read_text())['boundary']
    if args.mode == 'verify':
        verify(ls, lesson, valid_groups, boundary, args.seed,
               root_out / f'seed-{args.seed}', variant)
        return 0
    if args.mode == 'run':
        result = train(ls, lesson, train_groups, valid_groups, boundary, args.seed,
                       root_out / f'seed-{args.seed}', variant)
        _save_json({'results': [result], 'variant': args.variant,
                    'confirmation_opened': False}, root_out / 'report.json')
        return 0
    results = []
    seeds = tuple(int(value) for value in args.seeds.split(',') if value.strip())
    for seed in seeds:
        results.append(train(ls, lesson, train_groups, valid_groups, boundary, seed,
                             root_out / f'seed-{seed}', variant))
    passed = sum(1 for r in results if r['passed'])
    _save_json({'results': results, 'passed': passed, 'total': len(results),
                'variant': args.variant, 'confirmation_opened': False},
               root_out / 'arms-report.json')
    print(json.dumps({'arms_passed': passed, 'arms_total': len(results)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
