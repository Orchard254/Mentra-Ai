"""Measure the hard comparison categories at a scale the old gates could not.

The archived gates decided several lessons on a single wrong answer inside a
16-row category: 15/16 = 0.9375 against a required 1.0000. That denominator
cannot tell a real capability from a coin flip.

This script builds a *fresh, larger* examination set for the same categories,
verifies that none of it appears in any committed public data, and scores the
archived checkpoints on it. Nothing is trained, promoted or accepted.

    python research/failure-diagnosis/hard_category_scale.py [output.json]
"""
import itertools
import json
import math
import random
import sys
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import load_checkpoint, model_from_checkpoint
from mentra.data.foundations import ALPHABET, Row, make_lessons
from mentra.evaluation.operations import score_operations

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / 'datasets' / 'academy' / 'remediation'
OUTPUT = REPO / 'output'
SEED = 20261112
PER_CATEGORY = 128

CHECKPOINTS = [
    ('imported_same', 'output/imported/same-candidate.pt'),
    ('remediation_position1', 'output/first-position-remediation/position1-candidate.pt'),
    ('remediation_position2', 'output/second-position-remediation/position2-candidate.pt'),
    ('routing_v4_seed80', 'output/comparison-routing/v4/seed-80/candidate.pt'),
    ('routing_v4_seed82', 'output/comparison-routing/v4/seed-82/candidate.pt'),
]


def committed_prompts() -> set:
    """Every prompt in the committed public data and the foundation ladder."""
    prompts = set()
    for path in DATA.glob('*.jsonl'):
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                prompts.add(json.loads(line)['prompt'])
    for lesson in make_lessons():
        for split in (lesson.train, lesson.validation, lesson.exam):
            prompts.update(row.prompt for row in split)
    return prompts


def committed_operands() -> set:
    used = set()
    for prompt in committed_prompts():
        parts = prompt[:-1].split()
        if len(parts) == 3 and all(set(part) <= set(ALPHABET) for part in parts[1:]):
            used.add(parts[1])
            used.add(parts[2])
    if not DATA.exists():
        # The remediation folder was deleted at owner direction on 2026-11-17;
        # this frozen set was generated with its operands excluded. Pin it so
        # the archived exam stays reproducible without restoring deleted data.
        used.update(json.loads((REPO / 'research' / 'failure-diagnosis'
                                / 'historical-operands.json').read_text(encoding='utf-8')))
    return used


def partner(base: str, positions, forbidden: set, rng: random.Random) -> str:
    """A string that differs from `base` in exactly the given positions."""
    while True:
        candidate = list(base)
        for position in positions:
            candidate[position] = rng.choice([symbol for symbol in ALPHABET
                                              if symbol != base[position]])
        candidate = ''.join(candidate)
        if candidate not in forbidden:
            forbidden.add(candidate)
            return candidate


def build_set(per_category: int = PER_CATEGORY) -> dict:
    """Fresh category sets, disjoint from every committed prompt.

    Every category draws its own base operands, so no base is reused as a base
    in two categories. A partner string may coincide with another category's
    base; that only makes the examination harder, and the prompt-level
    disjointness check below is what guarantees separation from teaching data.
    """
    forbidden = committed_operands()
    rng = random.Random(SEED)
    free = [''.join(x) for x in itertools.product(ALPHABET, repeat=3)
            if ''.join(x) not in forbidden]
    rng.shuffle(free)
    cursor = {'index': 0}

    def take(count: int) -> list:
        start = cursor['index']
        cursor['index'] += count
        if cursor['index'] > len(free):
            raise ValueError('not enough fresh operands for the declared scale')
        return free[start:cursor['index']]

    categories = {}
    equal_bases = take(per_category)
    categories['same/equal'] = [Row(f'SAME {word} {word}=', '1') for word in equal_bases]
    for position, name in ((0, 'first'), (1, 'middle'), (2, 'last')):
        rows = []
        for base in take(per_category):
            other = partner(base, (position,), forbidden, rng)
            rows.append(Row(f'SAME {base} {other}=', '0'))
        categories[f'same/{name}'] = rows
    rows = []
    for base in take(per_category):
        other = partner(base, (0, 1, 2), forbidden, rng)
        rows.append(Row(f'SAME {base} {other}=', '0'))
    categories['same/all'] = rows
    for index in (1, 2, 3):
        position = index - 1
        others = [offset for offset in range(3) if offset != position]
        categories[f'position{index}/identical'] = [
            Row(f'POS{index} {word} {word}=', '1') for word in take(per_category)]
        off_target = []
        for base in take(per_category):
            other = partner(base, (others[0],), forbidden, rng)
            off_target.append(Row(f'POS{index} {base} {other}=', '1'))
        categories[f'position{index}/off_target'] = off_target
        target_only = []
        for base in take(per_category):
            other = partner(base, (position,), forbidden, rng)
            target_only.append(Row(f'POS{index} {base} {other}=', '0'))
        categories[f'position{index}/target_only'] = target_only
        # Both non-target positions differ: the target still matches, so the
        # answer is 1. Getting this label wrong would invent a failure.
        off_target_both = []
        for base in take(per_category):
            other = partner(base, tuple(others), forbidden, rng)
            off_target_both.append(Row(f'POS{index} {base} {other}=', '1'))
        categories[f'position{index}/off_target_both'] = off_target_both
        # The target differs and so does another position: the answer is 0.
        target_and_other = []
        for base in take(per_category):
            other = partner(base, (position, others[0]), forbidden, rng)
            target_and_other.append(Row(f'POS{index} {base} {other}=', '0'))
        categories[f'position{index}/target_and_other'] = target_and_other
    return categories


def wilson(correct: int, total: int) -> tuple:
    """95% Wilson interval for a proportion."""
    if not total:
        return (0.0, 0.0)
    z = 1.96
    proportion = correct / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    spread = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return (round(max(0.0, centre - spread), 4), round(min(1.0, centre + spread), 4))


def score_categories(model, categories: dict) -> dict:
    results = {}
    for name, rows in categories.items():
        score = score_operations(model, list(rows))
        low, high = wilson(score['correct'], score['total'])
        results[name] = {'correct': score['correct'], 'total': score['total'],
                          'accuracy': score['accuracy'],
                          'ci95': [low, high],
                          'termination_rate': score['termination_rate'],
                          'qualifies_at_0.95': score['accuracy'] >= 0.95}
    return results


def main(target: Path) -> dict:
    torch.set_num_threads(2)
    categories = build_set()
    committed = committed_prompts()
    overlap = {name: len({row.prompt for row in rows} & committed) for name, rows in categories.items()}
    if any(overlap.values()):
        raise RuntimeError(f'fresh set overlaps committed data: {overlap}')
    rows_path = REPO / 'research' / 'failure-diagnosis' / 'hard-category-set.jsonl'
    rows_path.write_text(''.join(
        json.dumps({'category': name, 'prompt': row.prompt, 'answer': row.answer}) + '\n'
        for name, rows in categories.items() for row in rows), encoding='utf-8')
    results = {}
    for name, relative in CHECKPOINTS:
        path = REPO / relative
        if not path.is_file():
            continue
        model = model_from_checkpoint(load_checkpoint(path), torch.device('cpu'))
        results[name] = score_categories(model, categories)
        worst = min(results[name].items(), key=lambda item: item[1]['accuracy'])
        print(json.dumps({'checkpoint': name,
                          'categories_measured': len(results[name]),
                          'worst_category': worst[0], 'worst': worst[1],
                          'categories_below_0.95': [key for key, value in results[name].items()
                                                     if not value['qualifies_at_0.95']]}),
              flush=True)
    report = {'seed': SEED, 'per_category': PER_CATEGORY,
              'categories': {name: len(rows) for name, rows in categories.items()},
              'overlap_with_committed_data': overlap,
              'committed_prompt_count': len(committed),
              'results': results,
              'note': ('read-only measurement of archived checkpoints on a fresh, larger '
                       'examination set; no training, no promotion, no acceptance')}
    target.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    destination = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        'research/failure-diagnosis/hard-category-scale.json')
    destination.parent.mkdir(parents=True, exist_ok=True)
    main(destination)
