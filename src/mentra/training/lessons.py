"""Bounded CPU lesson continuation with explicit replay and development gates."""
import json
import random
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch

from ..artifacts.checkpoints import (
    atomic_torch_save,
    file_sha256,
    load_checkpoint,
    model_from_checkpoint,
    model_weight_sha256,
    training_state,
)
from ..data.foundations import digest, make_lessons, validate_lessons
from ..evaluation.operations import qualifies, require_coverage, score_operations, selection_key
from ..modeling.transformer import MentraLM, ModelConfig
from .trainer import _save_json


def weight_digest(model):
    return model_weight_sha256(model)


def response_batch(records, context):
    inputs, targets = [], []
    for r in records:
        prefix = list(r.prompt.encode())
        sequence = list((r.prompt + r.answer + '\n').encode())
        if len(sequence) - 1 > context:
            raise ValueError('lesson exceeds model context')
        x, y = sequence[:-1], sequence[1:]
        y[:len(prefix) - 1] = [-100] * (len(prefix) - 1)
        inputs.append(x)
        targets.append(y)
    width = max(map(len, inputs))
    x = torch.zeros((len(inputs), width), dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, (a, b) in enumerate(zip(inputs, targets)):
        x[i, :len(a)] = torch.tensor(a)
        y[i, :len(b)] = torch.tensor(b)
    return x, y


def sample_records(records, rng, count, balanced=False):
    pools = {answer: tuple(r for r in records if r.answer == answer) for answer in {r.answer for r in records}}
    if balanced and set(pools) == {"0", "1"}:
        if count % 2:
            raise ValueError("balanced binary batch needs even count")
        return [rng.choice(pools[str(i % 2)]) for i in range(count)]
    return [rng.choice(records) for _ in range(count)]


def grouped_sample(groups, rng, count, balanced=False):
    """Draw `count` rows as complete declared groups.

    A group is a tuple of rows that must appear together in one batch. The
    routing lesson uses groups that hold two conflicting labels for the same
    operand pair, so the student cannot satisfy one member by memorising the
    operand content and has to route on the operation prefix.
    """
    if not groups:
        raise ValueError('grouped sampling needs declared groups')
    size = len(groups[0])
    if any(len(group) != size for group in groups):
        raise ValueError('declared groups must have equal size')
    if count % size:
        raise ValueError('grouped draw needs a whole number of groups')
    picked = []
    for _ in range(count // size):
        group = rng.choice(groups)
        if balanced and {row.answer for row in group} != {'0', '1'}:
            raise ValueError('balanced grouped draw needs one 0 and one 1 per group')
        picked.extend(group)
    return picked


def lesson_batch(lesson, previous, rng, balanced=False, replay_slots=8, replay_quota=None,
                 new_groups=None):
    count = replay_slots if previous else 0
    if not 0 <= count < 32 or (balanced and count % 2):
        raise ValueError('replay slots must leave new examples and an even balanced batch')
    if replay_quota is not None:
        if not previous or set(replay_quota) != {p.name for p in previous}:
            raise ValueError('quota must name every prior lesson exactly')
        if any(not isinstance(n, int) or n < 0 for n in replay_quota.values()) or sum(replay_quota.values()) != count:
            raise ValueError('quota must sum to replay slots')
    if new_groups:
        records = grouped_sample(new_groups, rng, 32 - count, balanced)
    else:
        records = sample_records(lesson.train, rng, 32-count, balanced)
    if replay_quota is not None:
        for p in previous:
            records += sample_records(p.train, rng, replay_quota[p.name], balanced)
    else:
        for _ in range(count):
            prior_rows = rng.choice(previous).train
            labels = {r.answer for r in prior_rows}
            if balanced and labels == {"0", "1"}:
                label = rng.choice(("0", "1"))
                prior_rows = tuple(r for r in prior_rows if r.answer == label)
            records.append(rng.choice(prior_rows))
    rng.shuffle(records)
    return records, count


def fit_lesson(model, lesson, previous, *, max_steps, seed, progress_path, balanced_answers=False,
               replay_slots=8, replay_quota=None, new_groups=None, check_interval=100):
    """Train on current and declared prior practice; never access any exam split."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    rng = random.Random(seed)
    before = weight_digest(model)
    original = {n: p.detach().clone() for n, p in model.named_parameters()}
    initial = score_operations(model, lesson.validation)
    initial_retention = {p.name: score_operations(model, p.validation) for p in previous}
    require_coverage(lesson.name, initial)
    for skill, score in initial_retention.items():
        require_coverage(skill, score)
    best_key = (-1.0, -float('inf'))
    best = None
    history = []
    tokens = new_examples = replay_examples = 0
    started = time.monotonic()
    for step in range(1, max_steps + 1):
        records, replay_count = lesson_batch(lesson, previous, rng, balanced_answers,
                                             replay_slots, replay_quota, new_groups)
        x, y = response_batch(records, model.cfg.context_size)
        model.train()
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        tokens += int((y != -100).sum())
        new_examples += 32 - replay_count
        replay_examples += replay_count
        if step == 1 or step % check_interval == 0 or step == max_steps:
            current = score_operations(model, lesson.validation)
            prior = {p.name: score_operations(model, p.validation) for p in previous}
            was_training = model.training
            model.eval()
            with torch.no_grad():
                vx, vy = response_batch(lesson.validation, model.cfg.context_size)
                _, public_loss = model(vx, vy)
            model.train(was_training)
            key = selection_key(lesson.name, current, prior, float(public_loss))
            if key > best_key:
                best_key = key
                best = (deepcopy(model.state_dict()), deepcopy(optimizer.state_dict()), step,
                        torch.get_rng_state().clone(), float(loss.detach()))
            item = {'step': step, 'answer_loss': float(loss.detach()),
                    'public_validation_loss': float(public_loss), 'selection_key': key,
                    'validation': current, 'retention_validation': prior}
            history.append(item)
            _save_json({'lesson': lesson.name, 'history': history}, progress_path)
            print(json.dumps({'lesson': lesson.name, 'step': step,
                              'loss': round(float(loss.detach()), 4), 'validation': current['accuracy'],
                              'prior': {k: v['accuracy'] for k, v in prior.items()}}), flush=True)
            if qualifies(lesson.name, current) and all(qualifies(p.name, prior[p.name]) for p in previous):
                # Select this passing candidate even if an earlier aggregate score tied.
                best = (deepcopy(model.state_dict()), deepcopy(optimizer.state_dict()), step,
                        torch.get_rng_state().clone(), float(loss.detach()))
                break
    state, opt, selected_step, rng_state, selected_loss = best
    model.load_state_dict(state, strict=True)
    optimizer.load_state_dict(opt)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        vx, vy = response_batch(lesson.validation, model.cfg.context_size)
        _, validation_loss = model(vx, vy)
    model.train(was_training)
    changed = sum(not torch.equal(p.detach(), original[n]) for n, p in model.named_parameters())
    if not changed:
        raise RuntimeError('no model tensors changed')
    return optimizer, {
        'initial_weights_sha256': before, 'final_weights_sha256': weight_digest(model),
        'changed_parameter_tensors': changed, 'optimizer_steps_executed': step,
        'selected_step': selected_step, 'selected_training_loss': selected_loss,
        'selected_validation_loss': float(validation_loss),
        'new_example_presentations': new_examples, 'replay_example_presentations': replay_examples,
        'answer_tokens_trained': tokens, 'replay_slots': replay_slots,
        'replay_quota': replay_quota, 'initial_validation': initial,
        'initial_retention_validation': initial_retention, 'history': history,
        'seconds': round(time.monotonic() - started, 3),
    }, rng_state


def run_foundations(output_dir, max_steps=1200):
    if max_steps < 1:
        raise ValueError('positive step cap required')
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError('output directory must be empty; preserve prior evidence')
    lessons = make_lessons()
    validate_lessons(lessons)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    cfg = ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2)
    model = MentraLM(cfg)
    root.mkdir(parents=True, exist_ok=True)
    protocol = {'seed': 42, 'data_seed': 1701, 'max_steps_per_lesson': max_steps,
                'batch_size': 32, 'replay_slots': 8, 'optimizer_reset_per_lesson': True,
                'learning_rate': 0.001, 'model': asdict(cfg), 'torch': str(torch.__version__),
                'parameters': model.parameter_count(), 'threads': 2,
                'promotion': 'development only; independent review pending',
                'exam_policy': 'withheld from fitting, deterministic, not externally sealed',
                'retention_policy': 'previous boundary exams reused; no more than .05 accuracy loss'}
    source = Path(__file__).resolve().parents[1]
    protocol['source_sha256'] = {str(p.relative_to(source)): file_sha256(p) for p in source.rglob('*.py')}
    for lesson in lessons:
        for label in ('train', 'validation', 'exam'):
            data = getattr(lesson, label)
            (root / f'{lesson.name}-{label}.jsonl').write_text(
                ''.join(json.dumps(asdict(r)) + '\n' for r in data), encoding='utf-8')
    _save_json(protocol, root / 'protocol.json')
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    parent_path = root / 'origin.pt'
    origin = training_state(model=model, optimizer=optimizer, step=0, data={}, training=protocol, best_val_loss=0.0)
    atomic_torch_save(origin, parent_path)
    previous = []
    boundary = {}
    results = []
    for lesson in lessons:
        parent_hash = file_sha256(parent_path)
        parent = load_checkpoint(parent_path)
        model = model_from_checkpoint(parent, torch.device('cpu'))
        inherited_digest = weight_digest(model)
        if previous and inherited_digest != results[-1]['training']['final_weights_sha256']:
            raise ValueError('parent model fingerprint mismatch')
        optimizer, trained, rng_state = fit_lesson(
            model, lesson, previous, max_steps=max_steps, seed=42 + len(previous),
            progress_path=root / f'{lesson.name}-progress.json')
        if trained['initial_weights_sha256'] != inherited_digest:
            raise RuntimeError('student reset detected')
        # First access to this lesson's exam for inference; no optimizer sees its labels.
        exam = score_operations(model, lesson.exam)
        retention = {p.name: score_operations(model, p.exam) for p in previous}
        passed = qualifies(lesson.name, exam) and all(
            qualifies(p.name, retention[p.name]) and
            retention[p.name]['accuracy'] >= boundary[p.name] - .05 - 1e-9 for p in previous)
        data = {label + '_sha256': digest(getattr(lesson, label)) for label in ('train', 'validation', 'exam')}
        child = training_state(model=model, optimizer=optimizer,
                               step=parent['step'] + trained['selected_step'], data=data,
                               training=protocol, best_val_loss=trained['selected_validation_loss'])
        child['cpu_rng_state'] = rng_state
        child['foundation'] = {'lesson': lesson.name, 'parent_sha256': parent_hash,
                               'development_pass': passed, 'officially_accepted': False,
                               'initial_weights_sha256': inherited_digest,
                               'final_weights_sha256': trained['final_weights_sha256']}
        candidate_path = root / f'{lesson.name}-candidate.pt'
        child_hash = atomic_torch_save(child, candidate_path)
        record = {'lesson': lesson.name, 'scope': lesson.scope, 'development_pass': passed,
                  'parent_sha256': parent_hash, 'candidate_sha256': child_hash,
                  'training': trained, 'exam': exam, 'retention': retention,
                  'constant_baseline_accuracy': 0.5 if lesson.name == 'same' else None}
        results.append(record)
        _save_json({'protocol': protocol, 'results': results,
                    'status': 'development_complete' if passed and len(results) == len(lessons)
                    else 'in_progress' if passed else 'stopped_failed_gate'}, root / 'report.json')
        print(json.dumps({'lesson': lesson.name, 'exam_accuracy': exam['accuracy'],
                          'development_pass': passed,
                          'retention': {k: v['accuracy'] for k, v in retention.items()}}), flush=True)
        if not passed:
            break
        if file_sha256(parent_path) != parent_hash:
            raise RuntimeError('parent checkpoint was modified')
        boundary[lesson.name] = exam['accuracy']
        previous.append(lesson)
        parent_path = candidate_path
    return results


def repair_comparison(parent_path, output_dir, max_steps=1200):
    """Rollback failed SAME and continue the same copying student with varied examples."""
    from ..data.foundations import make_comparison_repair
    if not 1 <= max_steps <= 1200:
        raise ValueError('repair budget must be 1..1200')
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError('output directory must be empty')
    parent_path = Path(parent_path)
    parent_hash = file_sha256(parent_path)
    parent = load_checkpoint(parent_path)
    meta = parent.get('foundation', {})
    if meta.get('lesson') != 'copy_sequence' or meta.get('development_pass') is not True:
        raise ValueError('repair requires the development-passing copy_sequence checkpoint')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(46)
    model = model_from_checkpoint(parent, torch.device('cpu'))
    if weight_digest(model) != meta.get('final_weights_sha256'):
        raise ValueError('parent weight digest mismatch')
    lesson = make_comparison_repair()
    previous = list(make_lessons()[:3])
    before = {p.name: score_operations(model, p.exam) for p in previous}
    root.mkdir(parents=True, exist_ok=True)
    protocol = {'seed': 46, 'data_seed': 2917, 'max_steps': max_steps,
                'parent_sha256': parent_hash, 'optimizer_reset': True, 'replay_slots': 8,
                'batch_size': 32, 'learning_rate': .001, 'per_class_threshold': .95,
                'per_negative_position_threshold': .95, 'officially_accepted': False,
                'source_sha256': {str(p.relative_to(Path(__file__).resolve().parents[1])): file_sha256(p)
                                  for p in Path(__file__).resolve().parents[1].rglob('*.py')}}
    _save_json(protocol, root/'protocol.json')
    for label in ('train', 'validation', 'exam'):
        (root/f'{label}.jsonl').write_text(''.join(json.dumps(asdict(r))+'\n'
                                                   for r in getattr(lesson, label)), encoding='utf-8')
    optimizer, trained, rng_state = fit_lesson(model, lesson, previous, max_steps=max_steps,
                                              seed=46, progress_path=root/'progress.json')
    exam = score_operations(model, lesson.exam)
    categories = {}
    for name, indices in [('first', (0,)), ('middle', (1,)), ('last', (2,)), ('all', (0, 1, 2))]:
        subset = []
        for r in lesson.exam:
            a, b = r.prompt[:-1].split()[1:]
            if tuple(i for i in range(3) if a[i] != b[i]) == indices:
                subset.append(r)
        categories[name] = score_operations(model, subset)
    retention = {p.name: score_operations(model, p.exam) for p in previous}
    passed = qualifies('same', exam) and all(s['accuracy'] >= .95 for s in categories.values()) and all(
        qualifies(p.name, retention[p.name]) and retention[p.name]['accuracy'] >=
        before[p.name]['accuracy'] - .05 - 1e-9 for p in previous)
    child = training_state(model=model, optimizer=optimizer,
                           step=parent['step'] + trained['selected_step'],
                           data={k+'_sha256': digest(getattr(lesson, k)) for k in ('train','validation','exam')},
                           training=protocol, best_val_loss=trained['selected_validation_loss'])
    child['cpu_rng_state'] = rng_state
    child['foundation'] = {'lesson': 'same_repair', 'parent_sha256': parent_hash,
                           'development_pass': passed, 'officially_accepted': False,
                           'initial_weights_sha256': trained['initial_weights_sha256'],
                           'final_weights_sha256': trained['final_weights_sha256']}
    child_hash = atomic_torch_save(child, root/'candidate.pt')
    if file_sha256(parent_path) != parent_hash:
        raise RuntimeError('parent was modified')
    result = {'status': 'development_pass' if passed else 'stopped_second_approach_failed',
              'protocol': protocol, 'candidate_sha256': child_hash, 'training': trained,
              'exam': exam, 'negative_positions': categories,
              'retention_before': before, 'retention_after': retention,
              'constant_baseline_accuracy': .5,
              'limits': 'single seed, local deterministic exam; prior exams reused for retention'}
    _save_json(result, root/'report.json')
    print(json.dumps({'status': result['status'], 'exam': exam['accuracy'],
                      'negative_positions': {k: v['accuracy'] for k,v in categories.items()},
                      'retention': {k: v['accuracy'] for k,v in retention.items()}}), flush=True)
    return result
