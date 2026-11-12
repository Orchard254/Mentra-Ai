"""Interference audit: why teaching a position skill breaks the SAME skill.

Read-only. Works from the committed public data and the preserved baseline
scores. Produces the numbers used by
research/comparison-design-review/DESIGN_REVIEW_2.md.

Questions answered:
1. Leak audit - do any lesson's TRAIN operand pairs appear in another
   lesson's VALIDATION split? (The reserved confirmation set is not touched.)
2. Conflict set - operand pairs that appear under two different operations
   with OPPOSITE labels (e.g. SAME FDB FDE -> 0 but POS1 FDB FDE -> 1).
3. Baseline link - is the student's failing context exactly the conflict
   structure?
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'datasets' / 'academy' / 'remediation'
sys.path.insert(0, str(ROOT / 'src'))

LESSONS = ('same', 'position1', 'position2', 'position3')


def load(name, split):
    suffix = {'train': '-train.jsonl', 'validation': '-validation.jsonl'}[split]
    path = DATA / f'{name}{suffix}'
    return [json.loads(line) for line in path.read_text().splitlines()]


def operands(prompt):
    op, left, right = prompt[:-1].split()
    return (left, right)


def structure(left, right):
    if len(left) != 3 or len(right) != 3:
        return 'other'
    diffs = [i for i in range(3) if left[i] != right[i]]
    if not diffs:
        return 'identical'
    if len(diffs) == 3:
        return 'all'
    return {0: 'first', 1: 'middle', 2: 'last'}[diffs[0]]


def main():
    report = {}

    by_lesson = {}
    for lesson in LESSONS:
        for split in ('train', 'validation'):
            by_lesson[(lesson, split)] = [
                {'pair': operands(r['prompt']), 'answer': r['answer'],
                 'structure': structure(*operands(r['prompt']))} for r in load(lesson, split)]

    # 1. leak audit: pair and operand overlap between splits across lessons
    train_pairs = defaultdict(set)
    valid_pairs = defaultdict(set)
    for (lesson, split), rows in by_lesson.items():
        for row in rows:
            if split == 'train':
                train_pairs[lesson].add(row['pair'])
            else:
                valid_pairs[lesson].add(row['pair'])
    leaks = {}
    for a in LESSONS:
        for b in LESSONS:
            if a == b:
                continue
            shared = train_pairs[a] & valid_pairs[b]
            if shared:
                leaks[f'{a}.train->{b}.validation'] = len(shared)
    train_ops = {name: {o for pair in train_pairs[name] for o in pair} for name in LESSONS}
    valid_ops = {name: {o for pair in valid_pairs[name] for o in pair} for name in LESSONS}
    operand_leaks = {}
    for a in LESSONS:
        for b in LESSONS:
            if a == b:
                continue
            shared = train_ops[a] & valid_ops[b]
            if shared:
                operand_leaks[f'{a}.train_operands->{b}.validation_operands'] = len(shared)
    report['pair_leaks_train_into_validation'] = leaks
    report['operand_leaks_train_into_validation'] = operand_leaks

    # 2. conflict set: same pair, two ops, opposite labels
    same_train = {row['pair']: row['answer'] for row in by_lesson[('same', 'train')]}
    conflicts = defaultdict(list)
    for lesson in ('position1', 'position2', 'position3'):
        for split in ('train', 'validation'):
            for row in by_lesson[(lesson, split)]:
                if row['pair'] in same_train and same_train[row['pair']] != row['answer']:
                    conflicts[lesson].append({'split': split, 'pair': list(row['pair']),
                                              'pos': row['answer'], 'same': same_train[row['pair']],
                                              'structure': row['structure']})
    report['conflict_pairs_by_lesson'] = {k: len(v) for k, v in sorted(conflicts.items())}
    report['conflict_split_breakdown'] = {
        lesson: dict(sorted({split: sum(1 for c in items if c['split'] == split)
                             for split in ('train', 'validation')}.items()))
        for lesson, items in sorted(conflicts.items())}
    report['conflict_examples'] = conflicts['position1'][:5]

    # 3. baseline link: which structures the parent fails on
    baseline = json.loads((ROOT / 'output' / 'comparison-rebuild' / 'baseline.json').read_text())
    link = {}
    for lesson in ('position1', 'position2', 'position3'):
        contexts = baseline['scores'][lesson]['position_contexts']
        link[lesson] = {k: f"{v['correct']}/{v['total']}" for k, v in sorted(contexts.items())}
    link['same'] = {k: f"{v['correct']}/{v['total']}"
                    for k, v in sorted(baseline['scores']['same']['negative_positions'].items())}
    report['baseline_contexts'] = link

    # conflict share per POS context: rows whose pair is a SAME-conflict pair
    same_all = dict(same_train)
    for split in ('validation',):
        for row in by_lesson[('same', split)]:
            same_all.setdefault(row['pair'], row['answer'])
    context_conflict = {}
    for lesson in ('position1', 'position2', 'position3'):
        counts = defaultdict(lambda: [0, 0])
        for row in by_lesson[(lesson, 'validation')]:
            key = row['pair']
            label = 'conflict' if same_all.get(key) not in (None, row['answer']) else 'no_conflict'
            counts[label][1] += 1
            if same_all.get(key) not in (None, row['answer']):
                counts[label][0] += 1
        context_conflict[lesson] = {k: v for k, v in sorted(counts.items())}
    report['validation_rows_that_are_conflict_pairs'] = context_conflict

    out = Path(__file__).resolve().parent / 'interference-audit.json'
    out.write_text(json.dumps(report, indent=1, sort_keys=True), encoding='utf-8')
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
