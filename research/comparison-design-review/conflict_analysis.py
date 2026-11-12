"""Root-cause diagnostic: how the position lessons collide with the SAME lesson.

Read-only. Answers three questions with the committed public data:

1. Which SAME cohorts does the verified parent already get wrong?
2. How many operand pairs appear in more than one lesson (SAME vs POS1/2/3)?
3. For those shared pairs, do the two lessons ask for OPPOSITE answers?

A pair that is "SAME -> 0" and "POS1 -> 1" on the same two strings is a
contradiction the student must resolve using the prompt prefix alone. The
student has 118,528 parameters, so the size of that conflict set is the
quantity that matters for the next protocol.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'datasets' / 'academy' / 'remediation'
sys.path.insert(0, str(ROOT / 'src'))


LESSONS = ('same', 'position1', 'position2', 'position3')


def rows(name):
    path = DATA / f'{name}-train.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()]


def validation(name):
    path = DATA / f'{name}-validation.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()]


def pair_of(prompt):
    op, left, right = prompt[:-1].split()
    return (left, right)


def same_category(left, right):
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

    same_pairs = {}
    for row in rows('same'):
        left, right = pair_of(row['prompt'])
        same_pairs[(left, right)] = row['answer']
    report['same_train_pairs'] = len(same_pairs)
    report['same_negative_by_structure'] = dict(sorted(
        {cat: sum(1 for (a, b), ans in same_pairs.items()
                   if ans == '0' and same_category(a, b) == cat)
         for cat in ('identical', 'first', 'middle', 'last', 'all')}.items()))

    conflicts = []
    shared = []
    for lesson in ('position1', 'position2', 'position3'):
        for row in rows(lesson) + validation(lesson):
            left, right = pair_of(row['prompt'])
            key = (left, right)
            if key in same_pairs:
                shared.append({'lesson': lesson, 'pair': list(key),
                               'pos_answer': row['answer'],
                               'same_answer': same_pairs[key],
                               'same_structure': same_category(left, right)})
                if same_pairs[key] != row['answer']:
                    conflicts.append(shared[-1])
    report['pairs_shared_with_same_train'] = len(shared)
    report['pairs_with_opposite_labels'] = len(conflicts)
    report['conflict_examples'] = conflicts[:8]
    report['shared_by_lesson'] = dict(sorted(
        {lesson: sum(1 for s in shared if s['lesson'] == lesson)
         for lesson in ('position1', 'position2', 'position3')}.items()))

    # How many SAME hard negatives are structurally POS "off-target positive"
    # pairs (target position matches, some other position differs)?
    pos_rows = {}
    for lesson in ('position1', 'position2', 'position3'):
        for row in rows(lesson) + validation(lesson):
            pos_rows.setdefault(lesson, {})[pair_of(row['prompt'])] = row['answer']
    off_target = {}
    for lesson, mapping in pos_rows.items():
        index = int(lesson[-1]) - 1
        count = 0
        for (a, b), ans in mapping.items():
            if ans != '1':
                continue
            if a[index] == b[index] and a != b:
                count += 1
        off_target[lesson] = count
    report['pos_answers_1_where_target_matches_but_strings_differ'] = off_target

    baseline = json.loads((ROOT / 'output' / 'comparison-rebuild' / 'baseline.json').read_text())
    same_score = baseline['scores']['same']
    report['baseline_same_accuracy'] = same_score['accuracy']
    report['baseline_same_cohorts'] = same_score['negative_positions']
    report['baseline_same_per_answer'] = same_score.get('per_answer', {})
    for lesson in ('position1', 'position2', 'position3'):
        report[f'baseline_{lesson}_contexts'] = baseline['scores'][lesson]['position_contexts']

    out = Path(__file__).resolve().parent / 'conflict-analysis.json'
    out.write_text(json.dumps(report, indent=1, sort_keys=True), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ('conflict_examples', 'baseline_same_cohorts',
                                   'baseline_position1_contexts')}, indent=1))
    print('conflict_examples')
    for c in conflicts[:8]:
        print('  ', c)
    print('baseline_same_cohorts', json.dumps(report['baseline_same_cohorts']))
    for lesson in ('position1', 'position2', 'position3'):
        print(f'baseline_{lesson}_contexts', json.dumps(report[f'baseline_{lesson}_contexts']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
