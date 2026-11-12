"""F2 lesson: identity copying over unfamiliar symbol combinations.

F2 is the second curriculum stage of the Academy: the student must learn to
copy an arbitrary byte-symbol sequence while preserving identity, boundaries
and order. Copying is deliberately not composition (K1) and not comparison
(F3); the answer is the sequence itself. This module fixes the **feasible**
F2 data design decided before any F2 training runs (owner review of PR #81,
finding B2: the original 160 fresh length-1/length-2 examinations were
mathematically impossible - the 16-symbol alphabet holds only 16 length-1
and 256 length-2 sequences, less than one 160-item disjoint examination
plus its confirmation twin).

Design (every pool count is verified by ``audit_pool_counts`` and by unit
tests before any training budget is spent):

* Lengths are **3-6**, taught and examined: per-length examinations and
  per-length results are reported, but these are **unfamiliar combinations
  of familiar lengths**, not unseen-length claims (no examination length is
  withheld from training).
* Examination categories are four per-length buckets plus four structural
  counterexamples a shortcut cannot pass: ``all_unique``,
  ``contains_repeat``, ``first_eq_last`` and ``adjacent_double``. A
  ``uniform`` (all-identical) category was dropped: lengths 3-6 hold only
  64 such sequences, far below the 128-item category floor.
* Teaching covers every symbol in first position at every length; teaching,
  validation and both examinations are pairwise disjoint.

Every label is recomputed from the prompt by :func:`copy_answer`.
"""
from __future__ import annotations

import math
import random

from .foundations import Lesson, Row, digest

ALPHABET = 'ABCDEFGHIJKLMNOP'
PROMPT_PREFIX = 'COPY '
LENGTHS = (3, 4, 5, 6)
LESSON_NAME = 'copy'
LESSON_DATA_SEED = 20261122
CONFIRMATION_DATA_SEED = 20261123
MIN_CATEGORY_ITEMS = 128
EXAM_PER_CATEGORY = 200
TEACHING_TOTAL = 384
VALIDATION_TOTAL = 256

COPY_LENGTH_CATEGORIES = tuple(f'length:{n}' for n in LENGTHS)
COPY_SHAPE_CATEGORIES = ('shape:all_unique', 'shape:contains_repeat',
                         'shape:first_eq_last', 'shape:adjacent_double')
EXAM_CATEGORIES = COPY_LENGTH_CATEGORIES + COPY_SHAPE_CATEGORIES


def copy_prompt(sequence: str) -> str:
    if not sequence or len(sequence) not in LENGTHS:
        raise ValueError('invalid copy sequence length')
    if any(symbol not in ALPHABET for symbol in sequence):
        raise ValueError('unknown copy symbol')
    return f'{PROMPT_PREFIX}{sequence}='


def copy_answer(prompt: str) -> str:
    """Recompute the answer of a copy prompt from the prompt alone."""
    if not prompt.startswith(PROMPT_PREFIX) or not prompt.endswith('='):
        raise ValueError('invalid copy prompt')
    sequence = prompt[len(PROMPT_PREFIX):-1]
    if len(sequence) not in LENGTHS:
        raise ValueError('invalid copy sequence length')
    if any(symbol not in ALPHABET for symbol in sequence):
        raise ValueError('unknown copy symbol')
    return sequence


def is_all_unique(sequence: str) -> bool:
    return len(set(sequence)) == len(sequence)


def contains_repeat(sequence: str) -> bool:
    return not is_all_unique(sequence)


def first_eq_last(sequence: str) -> bool:
    return len(sequence) > 1 and sequence[0] == sequence[-1]


def adjacent_double(sequence: str) -> bool:
    return any(a == b for a, b in zip(sequence, sequence[1:]))


SHAPE_PREDICATES = {
    'shape:all_unique': is_all_unique,
    'shape:contains_repeat': contains_repeat,
    'shape:first_eq_last': first_eq_last,
    'shape:adjacent_double': adjacent_double,
}


def _row(sequence: str) -> Row:
    prompt = copy_prompt(sequence)
    return Row(prompt, copy_answer(prompt))


def audit_pool_counts() -> dict:
    """Exact feasibility audit of every pool this lesson draws from.

    Closed-form counts (the unit tests cross-check them against exhaustive
    enumeration at length 3). The preregistration cites this table; any
    reduced alphabet or added category must re-run the audit.
    """
    counts = {'length': {str(n): len(ALPHABET) ** n for n in range(1, 7)}}
    counts['length_3_to_6'] = sum(counts['length'][str(n)] for n in LENGTHS)
    total = {n: len(ALPHABET) ** n for n in LENGTHS}
    unique = {n: math.perm(len(ALPHABET), n) for n in LENGTHS}
    first_last = {n: len(ALPHABET) ** (n - 1) for n in LENGTHS}
    counts['shape:all_unique'] = {str(n): unique[n] for n in LENGTHS}
    counts['shape:all_unique']['total'] = sum(unique.values())
    counts['shape:contains_repeat'] = {str(n): total[n] - unique[n] for n in LENGTHS}
    counts['shape:contains_repeat']['total'] = sum(total[n] - unique[n] for n in LENGTHS)
    counts['shape:first_eq_last'] = {str(n): first_last[n] for n in LENGTHS}
    counts['shape:first_eq_last']['total'] = sum(first_last.values())
    counts['shape:adjacent_double'] = {str(n): total[n] - len(ALPHABET) * (len(ALPHABET) - 1) ** (n - 1) for n in LENGTHS}
    counts['shape:adjacent_double']['total'] = sum(counts['shape:adjacent_double'][str(n)] for n in LENGTHS)
    counts['uniform_3_to_6'] = len(LENGTHS) * len(ALPHABET)
    return counts


def _sample(rng, used, lengths, accept, limit=10000):
    """A fresh sequence accepted by the predicate; ``lengths`` tried uniformly."""
    for _ in range(limit):
        length = lengths[rng.randrange(len(lengths))]
        sequence = ''.join(rng.choice(ALPHABET) for _ in range(length))
        if sequence in used or not accept(sequence):
            continue
        used.add(sequence)
        return sequence
    raise ValueError('could not sample a fresh sequence')


def _per_length_count(items: int) -> dict:
    per = {n: items // len(LENGTHS) for n in LENGTHS}
    for n in LENGTHS[:items % len(LENGTHS)]:
        per[n] += 1
    return per


def _teaching(rng, used):
    """Worked examples: every symbol first-positioned at every length, then varied shapes."""
    rows = []
    for n in LENGTHS:
        for symbol in ALPHABET:
            sequence = None
            for _ in range(10000):
                candidate = symbol + ''.join(rng.choice(ALPHABET) for _ in range(n - 1))
                if candidate not in used:
                    sequence = candidate
                    break
            if sequence is None:
                raise ValueError('could not sample a fresh first-position sequence')
            used.add(sequence)
            rows.append(_row(sequence))
    # Varied shapes a copying shortcut must survive.
    for shape in ('all_unique', 'first_eq_last', 'adjacent_double', 'contains_repeat'):
        predicate = SHAPE_PREDICATES[f'shape:{shape}']
        for _ in range(40):
            rows.append(_row(_sample(rng, used, LENGTHS, predicate)))
    while len(rows) < TEACHING_TOTAL:
        rows.append(_row(_sample(rng, used, LENGTHS, lambda s: True)))
    return tuple(rows[:TEACHING_TOTAL])


def _validation(rng, used):
    rows = []
    for n in LENGTHS:
        for _ in range(_per_length_count(VALIDATION_TOTAL)[n]):
            rows.append(_row(_sample(rng, used, (n,), lambda s: True)))
    return tuple(rows)


def _examination(rng, used):
    """The withheld examination: per-length buckets plus structural counterexamples."""
    rows = []
    for n in LENGTHS:
        for _ in range(EXAM_PER_CATEGORY):
            rows.append(_row(_sample(rng, used, (n,), lambda s: True)))
    per_length = _per_length_count(EXAM_PER_CATEGORY)
    for name, predicate in SHAPE_PREDICATES.items():
        for n in LENGTHS:
            for _ in range(per_length[n]):
                rows.append(_row(_sample(rng, used, (n,), predicate)))
    return tuple(rows)


def categorize(rows) -> dict:
    """Split a set of exam rows into the declared examination categories."""
    buckets = {name: [] for name in EXAM_CATEGORIES}
    for row in rows:
        sequence = row.prompt[len(PROMPT_PREFIX):-1]
        buckets[f'length:{len(sequence)}'].append(row)
        for name, predicate in SHAPE_PREDICATES.items():
            if predicate(sequence):
                buckets[name].append(row)
    return {name: tuple(items) for name, items in buckets.items()}


def make_copy_confirmation(lesson: Lesson, *, seed: int = CONFIRMATION_DATA_SEED):
    """A fresh, untouched confirmation examination, disjoint from `lesson`.

    Same categories and floors as the withheld examination, own data seed,
    never used for selection or threshold setting. Every prompt is disjoint
    from teaching, validation and examination prompts of `lesson`, every
    answer is recomputed by the oracle, and every preregistered category
    holds at least MIN_CATEGORY_ITEMS fresh items.
    """
    rng = random.Random(seed)
    used = {row.prompt[len(PROMPT_PREFIX):-1]
            for split in (lesson.train, lesson.validation, lesson.exam) for row in split}
    confirmation = _examination(rng, used)
    prompts = [row.prompt for row in confirmation]
    if len(set(prompts)) != len(prompts):
        raise ValueError('duplicate confirmation prompt')
    for row in confirmation:
        if copy_answer(row.prompt) != row.answer:
            raise ValueError(f'incorrect confirmation answer key: {row.prompt}')
    categories = categorize(confirmation)
    for name, bucket in categories.items():
        if len(bucket) < MIN_CATEGORY_ITEMS:
            raise ValueError(f'thin confirmation category {name}: {len(bucket)}')
    return confirmation


def validate_copy_confirmation(rows, lesson: Lesson) -> dict:
    """Fail closed on confirmation leakage, wrong labels or thin categories."""
    prompts = [row.prompt for row in rows]
    if len(set(prompts)) != len(prompts):
        raise ValueError('duplicate confirmation prompt')
    lesson_prompts = {row.prompt for split in (lesson.train, lesson.validation, lesson.exam)
                      for row in split}
    overlap = set(prompts) & lesson_prompts
    if overlap:
        raise ValueError(f'confirmation overlaps the lesson: {sorted(overlap)[:3]}')
    for row in rows:
        if copy_answer(row.prompt) != row.answer:
            raise ValueError(f'incorrect confirmation answer key: {row.prompt}')
    categories = categorize(rows)
    for name, bucket in categories.items():
        if len(bucket) < MIN_CATEGORY_ITEMS:
            raise ValueError(f'thin confirmation category {name}: {len(bucket)}')
    return {'items': len(rows),
            'sha256': digest(rows),
            'category_items': {name: len(bucket) for name, bucket in categories.items()}}


def make_copy_lesson(seed: int = LESSON_DATA_SEED,
                     exclude: tuple[Row, ...] | None = None) -> Lesson:
    """Teaching, public validation and the withheld examination of the F2 task.

    `exclude` optionally carries rows of another examination whose prompts
    must stay out of the freshly generated examination. This enables
    generating a fresh, disjoint confirmation examination (mirroring the
    `exclude` pattern of `make_code_confirmation`).
    """
    rng = random.Random(seed)
    used: set[str] = set()
    train = _teaching(rng, used)
    validation = _validation(rng, used)
    if exclude is not None:
        used |= {row.prompt[len(PROMPT_PREFIX):-1] for row in exclude}
    exam = _examination(rng, used)
    lesson = Lesson(LESSON_NAME, train, validation, exam,
                    'F2 identity copying over unfamiliar combinations of familiar '
                    'lengths 3-6; the answer is the sequence itself')
    validate_copy_lesson(lesson)
    if exclude is not None:
        excluded_prompts = {row.prompt for row in exclude}
        overlap = excluded_prompts & {row.prompt for row in lesson.exam}
        if overlap:
            raise ValueError(f'fresh examination overlaps excluded items: '
                             f'{sorted(overlap)[:3]}')
    return lesson


def validate_copy_lesson(lesson: Lesson) -> dict:
    """Fail closed on wrong labels, split leakage, thin categories or missing coverage."""
    splits = {'train': lesson.train, 'validation': lesson.validation, 'exam': lesson.exam}
    for name, split in splits.items():
        if not split:
            raise ValueError(f'empty copy split: {name}')
        if len({row.prompt for row in split}) != len(split):
            raise ValueError(f'duplicate copy prompt in {name}')
        for row in split:
            if copy_answer(row.prompt) != row.answer:
                raise ValueError(f'incorrect copy answer key in {name}: {row.prompt}')
    prompts = {name: {row.prompt for row in split} for name, split in splits.items()}
    names = list(splits)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            if prompts[first] & prompts[second]:
                raise ValueError(f'copy split overlap: {first}/{second}')
    for n in LENGTHS:
        first_symbols = {row.prompt[len(PROMPT_PREFIX)] for row in lesson.train
                         if len(row.prompt) - len(PROMPT_PREFIX) - 1 == n}
        if first_symbols != set(ALPHABET):
            raise ValueError(f'copy teaching set misses a first-position symbol at length {n}')
    categories = categorize(lesson.exam)
    for name, bucket in categories.items():
        if len(bucket) < MIN_CATEGORY_ITEMS:
            raise ValueError(f'thin examination category {name}: {len(bucket)}')
    return {'train': len(lesson.train), 'validation': len(lesson.validation),
            'exam': len(lesson.exam),
            'train_sha256': digest(lesson.train), 'validation_sha256': digest(lesson.validation),
            'exam_sha256': digest(lesson.exam),
            'category_items': {name: len(rows) for name, rows in categories.items()}}
