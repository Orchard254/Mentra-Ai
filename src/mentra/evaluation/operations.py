"""Batched greedy exact-response scoring; an answer must terminate with newline."""
from collections import defaultdict

import torch


@torch.no_grad()
def score_operations(model, records, max_bytes=5):
    grouped = defaultdict(list)
    for record in records:
        grouped[len(record.prompt.encode())].append(record)
    correct = 0
    terminated = 0
    per_answer = defaultdict(lambda: {'correct': 0, 'total': 0})
    failures = []
    negative_positions = defaultdict(lambda: {"correct": 0, "total": 0})
    comparison_lengths = set()
    position_contexts = defaultdict(lambda: {"correct": 0, "total": 0})
    was_training = model.training
    model.eval()
    try:
        for group in grouped.values():
            for start in range(0, len(group), 128):
                batch = group[start:start + 128]
                if len(batch[0].prompt.encode()) + max_bytes > model.cfg.context_size:
                    raise ValueError('response would exceed context')
                tokens = torch.tensor([list(r.prompt.encode()) for r in batch], dtype=torch.long)
                outputs = [[] for _ in batch]
                done = [False] * len(batch)
                for _ in range(max_bytes):
                    logits, _ = model(tokens)
                    following = logits[:, -1].argmax(-1)
                    for i, byte in enumerate(following.tolist()):
                        if not done[i]:
                            if byte == 10:
                                done[i] = True
                            else:
                                outputs[i].append(byte)
                    tokens = torch.cat((tokens, following[:, None]), dim=1)
                    if all(done):
                        break
                for r, output, stopped in zip(batch, outputs, done):
                    answer = bytes(output).decode('utf-8', errors='replace')
                    ok = stopped and answer == r.answer
                    terminated += int(stopped)
                    if r.prompt.startswith('SAME '):
                        parts = r.prompt.removesuffix('=').split()[1:]
                        if len(parts) == 2 and len(parts[0]) == len(parts[1]) and len(parts[0]) > 1:
                            left, right = parts
                            length = len(left)
                            comparison_lengths.add(length)
                            changed = tuple(i for i in range(length) if left[i] != right[i])
                            category = ('first' if changed == (0,) else 'last' if changed == (length-1,)
                                        else 'middle' if length == 3 and changed == (1,)
                                        else 'all' if len(changed) == length else 'other')
                            if changed:
                                counts = negative_positions[f'{length}:{category}']
                                counts['correct'] += int(ok)
                                counts['total'] += 1
                    elif r.prompt.split()[0] in ('POS1', 'POS2', 'POS3'):
                        op, *parts = r.prompt.removesuffix('=').split()
                        if len(parts) == 2 and all(len(x) == 3 for x in parts):
                            left, right = parts
                            index = int(op[-1])-1
                            if left == right:
                                category = 'identical_positive'
                            elif left[index] == right[index]:
                                category = 'off_target_positive'
                            elif sum(a != b for a,b in zip(left,right)) == 1:
                                category = 'target_only_negative'
                            else:
                                category = 'target_with_other_negative'
                            counts = position_contexts[category]
                            counts['correct'] += int(ok)
                            counts['total'] += 1
                    correct += int(ok)
                    per_answer[r.answer]['correct'] += int(ok)
                    per_answer[r.answer]['total'] += 1
                    if not ok and len(failures) < 12:
                        failures.append({'prompt': r.prompt, 'expected': r.answer,
                                         'actual': answer, 'terminated': stopped})
    finally:
        model.train(was_training)
    return {'correct': correct, 'total': len(records),
            'accuracy': correct / len(records) if records else 0.0,
            'terminated': terminated,
            'termination_rate': terminated / len(records) if records else 0.0,
            'per_answer': dict(per_answer), 'failures': failures,
            'comparison_lengths': sorted(comparison_lengths),
            'negative_positions': dict(negative_positions), 'position_contexts': dict(position_contexts)}


BINARY_SKILLS = {'same', 'symbol', 'position1', 'position2', 'position3', 'combine', 'routing'}


def required_metric_values(name, score):
    """Named required metrics for a skill: accuracy, class, context, cohort.

    The names are stable so a retention boundary can be compared metric by
    metric instead of as one accuracy scalar.
    """
    values = {'accuracy': score['accuracy']}
    if name in BINARY_SKILLS:
        for label in ('0', '1'):
            counts = score.get('per_answer', {}).get(label, {})
            values[f'class:{label}'] = counts.get('correct', 0) / counts['total'] if counts.get('total', 0) else 0.
    if name in {'position1', 'position2', 'position3'}:
        for category in ('identical_positive', 'off_target_positive',
                         'target_only_negative', 'target_with_other_negative'):
            counts = score.get('position_contexts', {}).get(category, {})
            values[f'context:{category}'] = counts.get('correct', 0) / counts['total'] if counts.get('total', 0) else 0.
    if name == 'same':
        for length in score.get('comparison_lengths', []):
            categories = ('first', 'last', 'all') if length == 2 else ('first', 'middle', 'last', 'all')
            for category in categories:
                counts = score.get('negative_positions', {}).get(f'{length}:{category}', {})
                values[f'cohort:{length}:{category}'] = counts.get('correct', 0) / counts['total'] if counts.get('total', 0) else 0.
    return values


def required_accuracies(name, score):
    values = list(required_metric_values(name, score).values())
    return values


def selection_key(name, current, retained, validation_loss):
    """Rank weakest required metric, then public answer loss; no pass thresholds."""
    import math
    if not math.isfinite(validation_loss):
        raise ValueError('nonfinite validation loss')
    values = required_accuracies(name, current)
    for skill, score in retained.items():
        values.extend(required_accuracies(skill, score))
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError('invalid selection metric')
    return min(values), -validation_loss


def qualifies(name, score):
    threshold = 1.0 if name in ('engine', 'copy_symbol') else 0.95
    return all(value >= threshold for value in required_accuracies(name, score))


def require_coverage(name, score):
    """Reject incomplete public validation before spending a training budget."""
    required = []
    if name in BINARY_SKILLS:
        required.extend(score.get('per_answer', {}).get(label, {}) for label in ('0', '1'))
    if name in {'position1', 'position2', 'position3'}:
        required.extend(score.get('position_contexts', {}).get(category, {}) for category in (
            'identical_positive', 'off_target_positive', 'target_only_negative', 'target_with_other_negative'))
    if name == 'same':
        for length in score.get('comparison_lengths', []):
            categories = ('first', 'last', 'all') if length == 2 else ('first', 'middle', 'last', 'all')
            required.extend(score.get('negative_positions', {}).get(f'{length}:{category}', {}) for category in categories)
    if any(not counts.get('total', 0) for counts in required):
        raise ValueError(f'{name}: missing required validation coverage')
