"""F1 lesson: an input-dependent code rule over unfamiliar symbol combinations.

F1 is the first curriculum stage of the Academy: the student must learn
*distinct input-to-output responses* and apply an elementary rule to
combinations it has never seen. The lesson is deliberately **not** copying
(F2), not comparison (F3) and not a transformation (F4): the answer is a code
label, never a copy of the input and never a relation between two inputs.

The rule is a learned table plus one position rule:

    ``CODE <operand>=``  ->  the code of the operand's **first** symbol.

The sixteen familiar symbols are partitioned into four groups with a fixed,
arbitrary membership. The partition is not given in the prompt, so the student
has to learn it; the code labels (``Q``, ``R``, ``S``, ``T``) lie outside the
input alphabet, so a correct answer can never be a copy of the input.

Every label is recomputed from the prompt by :func:`code_answer`, so a
reviewer can check the whole lesson without a model. The examination
categories are part of the lesson design because a single accuracy number
cannot see a student that answers only the easy shapes.
"""
from __future__ import annotations

import random

from .foundations import Lesson, Row, digest

ALPHABET = 'ABCDEFGHIJKLMNOP'
PROMPT_PREFIX = 'CODE '
GROUP_CODES = ('Q', 'R', 'S', 'T')
GROUP_MEMBERS = {
    'Q': ('A', 'E', 'J', 'N'),
    'R': ('B', 'F', 'K', 'P'),
    'S': ('C', 'H', 'L', 'O'),
    'T': ('D', 'G', 'I', 'M'),
}
MAX_OPERAND_LENGTH = 4
MIN_CATEGORY_ITEMS = 128
LESSON_NAME = 'code'

# One category per answer class, plus four structural slices that a student
# can only pass by attending to the first symbol rather than to a shortcut
# such as "the group of the most common symbol" or "the alphabetically first
# symbol".
CODE_CATEGORIES = tuple(f'code:{code}' for code in GROUP_CODES)
STRUCTURE_CATEGORIES = ('structure:uniform_group', 'structure:mixed_groups',
                         'structure:first_is_minority', 'structure:first_not_smallest')
EXAM_CATEGORIES = CODE_CATEGORIES + STRUCTURE_CATEGORIES

TEACHING_SINGLE = 16
TEACHING_PER_CODE = 24
VALIDATION_PER_CODE = 64
EXAM_PER_CATEGORY = 160
CONFIRMATION_DATA_SEED = 20261115


def group_of(symbol: str) -> str:
    """The code of one symbol; the only source of the label mapping."""
    for code, members in GROUP_MEMBERS.items():
        if symbol in members:
            return code
    raise ValueError(f'unknown symbol: {symbol!r}')


def code_prompt(operand: str) -> str:
    if not operand or len(operand) > MAX_OPERAND_LENGTH:
        raise ValueError('invalid code operand length')
    if any(symbol not in ALPHABET for symbol in operand):
        raise ValueError('unknown code symbol')
    return f'{PROMPT_PREFIX}{operand}='


def code_answer(prompt: str) -> str:
    """Recompute the answer of a code prompt from the prompt alone."""
    if not prompt.startswith(PROMPT_PREFIX) or not prompt.endswith('='):
        raise ValueError('invalid code prompt')
    operand = prompt[len(PROMPT_PREFIX):-1]
    if not operand or len(operand) > MAX_OPERAND_LENGTH:
        raise ValueError('invalid code operand length')
    if any(symbol not in ALPHABET for symbol in operand):
        raise ValueError('unknown code symbol')
    return group_of(operand[0])


def operand_groups(operand: str) -> tuple[str, ...]:
    return tuple(group_of(symbol) for symbol in operand)


def _row(operand: str) -> Row:
    prompt = code_prompt(operand)
    return Row(prompt, code_answer(prompt))


def _sample_operand(rng, used, lengths, accept) -> str:
    """A fresh operand accepted by the predicate; lengths are tried in order."""
    for _ in range(10000):
        length = lengths[rng.randrange(len(lengths))]
        operand = ''.join(rng.choice(ALPHABET) for _ in range(length))
        if operand in used or not accept(operand):
            continue
        used.add(operand)
        return operand
    raise ValueError('could not sample a fresh operand')


def _teaching(rng, used) -> tuple[Row, ...]:
    """Worked examples: every symbol, then varied combinations."""
    rows = []
    for symbol in ALPHABET:
        operand = symbol
        used.add(operand)
        rows.append(_row(operand))
    per_code = {code: 0 for code in GROUP_CODES}
    for _ in range(TEACHING_PER_CODE * len(GROUP_CODES)):
        wanted = min(GROUP_CODES, key=lambda code: per_code[code])

        def accept(operand, wanted=wanted):
            return (group_of(operand[0]) == wanted
                    and any(group_of(symbol) != wanted for symbol in operand))

        index = per_code[wanted]
        lengths = (2, 3, 4) if index % 3 else (3, 4)
        operand = _sample_operand(rng, used, lengths, accept)
        rows.append(_row(operand))
        per_code[wanted] += 1
    return tuple(rows)


def _validation(rng, used) -> tuple[Row, ...]:
    rows = []
    for code in GROUP_CODES:
        for index in range(VALIDATION_PER_CODE):
            def accept(operand, code=code):
                return (group_of(operand[0]) == code
                        and any(group_of(symbol) != code for symbol in operand))

            if index < 16:
                lengths = (2,)
            elif index < 40:
                lengths = (3,)
            else:
                lengths = (4,)
            operand = _sample_operand(rng, used, lengths, accept)
            rows.append(_row(operand))
    return tuple(rows)


def _exam(rng, used) -> tuple[Row, ...]:
    """The withheld examination: balanced classes and structural counterexamples."""
    rows = []
    for code in GROUP_CODES:
        for index in range(EXAM_PER_CATEGORY):
            def accept(operand, code=code):
                return (group_of(operand[0]) == code
                        and any(group_of(symbol) != code for symbol in operand))

            if index < 16:
                lengths = (2,)
            elif index < 88:
                lengths = (3,)
            else:
                lengths = (4,)
            operand = _sample_operand(rng, used, lengths, accept)
            rows.append(_row(operand))
    # Every symbol in one group: the easy shape a shortcut also gets right.
    for index in range(EXAM_PER_CATEGORY):
        code = GROUP_CODES[index % len(GROUP_CODES)]
        members = GROUP_MEMBERS[code]

        def accept(operand, members=members):
            return all(symbol in members for symbol in operand)

        operand = _sample_operand(rng, used, (3, 4), accept)
        rows.append(_row(operand))
    # The first symbol's group occurs exactly once: "the common group" fails.
    for index in range(EXAM_PER_CATEGORY):
        code = GROUP_CODES[index % len(GROUP_CODES)]

        def accept(operand, code=code):
            groups = operand_groups(operand)
            return (groups[0] == code and groups.count(code) == 1
                    and any(group != code for group in groups))

        operand = _sample_operand(rng, used, (3, 4), accept)
        rows.append(_row(operand))
    # The first symbol is not the alphabetically smallest one.
    for index in range(EXAM_PER_CATEGORY):
        code = GROUP_CODES[index % len(GROUP_CODES)]

        def accept(operand, code=code):
            return (group_of(operand[0]) == code
                    and operand[0] != min(operand)
                    and any(group_of(symbol) != code for symbol in operand))

        operand = _sample_operand(rng, used, (3, 4), accept)
        rows.append(_row(operand))
    return tuple(rows)


def categorize(rows) -> dict:
    """Split a set of exam rows into the declared examination categories."""
    buckets: dict[str, list[Row]] = {name: [] for name in EXAM_CATEGORIES}
    for row in rows:
        operand = row.prompt[len(PROMPT_PREFIX):-1]
        groups = operand_groups(operand)
        buckets[f'code:{row.answer}'].append(row)
        if len(set(groups)) == 1:
            buckets['structure:uniform_group'].append(row)
        else:
            buckets['structure:mixed_groups'].append(row)
        if groups.count(groups[0]) == 1:
            buckets['structure:first_is_minority'].append(row)
        if operand[0] != min(operand):
            buckets['structure:first_not_smallest'].append(row)
    return {name: tuple(rows) for name, rows in buckets.items()}


def make_code_confirmation(lesson: Lesson, *, seed: int = CONFIRMATION_DATA_SEED,
                            per_class: int = EXAM_PER_CATEGORY,
                            exclude: tuple[Row, ...] | None = None) -> tuple[Row, ...]:
    """A fresh, untouched confirmation examination, disjoint from `lesson`.

    The confirmation examination is generated once, with its own data seed, and
    is never used for selection, checkpointing or threshold setting. Every
    prompt is verified disjoint from every teaching, validation and examination
    prompt of `lesson`, every answer is recomputed by the oracle, and every
    preregistered category holds at least MIN_CATEGORY_ITEMS fresh items. It is
    the independent confirmation required before any F1 acceptance decision.

    ``exclude`` optionally carries the rows of another frozen examination
    whose prompts must also stay out of the items generated here; the
    operands are excluded by the same mechanism. The F1 retention
    examination (F2 contract) uses this to stay disjoint from the 20261115
    frozen confirmation. Generation is unchanged when ``exclude`` is omitted.
    """
    rng = random.Random(seed)
    # `_sample_operand` tracks bare operands, so seed `used` with operands, not
    # full prompts; prompt-level disjointness is re-verified afterwards.
    used = {row.prompt[len(PROMPT_PREFIX):-1] for split in (lesson.train, lesson.validation, lesson.exam)
            for row in split}
    if exclude is not None:
        used |= {row.prompt[len(PROMPT_PREFIX):-1] for row in exclude}
    rows = []

    def class_accept(code):
        def accept(operand, code=code):
            return (group_of(operand[0]) == code
                    and any(group_of(symbol) != code for symbol in operand))
        return accept

    # Class axis: one category per answer class. The exact length schedule of
    # the development examination is deliberately not reused - the fresh pool
    # of length-2 operands is largely consumed by the lesson - only the code
    # class membership and the >=128-item floor per class are kept.
    for code in GROUP_CODES:
        for index in range(per_class):
            operand = _sample_operand(rng, used, (2, 3, 4), class_accept(code))
            rows.append(_row(operand))
    # Structure axis: uniform group (the easy shape), first-is-minority and
    # first-not-smallest (the shortcut killers), all fresh operands.
    for index in range(per_class):
        code = GROUP_CODES[index % len(GROUP_CODES)]
        members = GROUP_MEMBERS[code]

        def uniform_accept(operand, members=members):
            return all(symbol in members for symbol in operand)

        operand = _sample_operand(rng, used, (3, 4), uniform_accept)
        rows.append(_row(operand))
    for index in range(per_class):
        code = GROUP_CODES[index % len(GROUP_CODES)]

        def minority_accept(operand, code=code):
            groups = operand_groups(operand)
            return (groups[0] == code and groups.count(code) == 1
                    and any(group != code for group in groups))

        operand = _sample_operand(rng, used, (3, 4), minority_accept)
        rows.append(_row(operand))
    for index in range(per_class):
        code = GROUP_CODES[index % len(GROUP_CODES)]

        def not_smallest_accept(operand, code=code):
            return (group_of(operand[0]) == code
                    and operand[0] != min(operand)
                    and any(group_of(symbol) != code for symbol in operand))

        operand = _sample_operand(rng, used, (3, 4), not_smallest_accept)
        rows.append(_row(operand))
    confirmation = tuple(rows)
    prompts = [row.prompt for row in confirmation]
    if len(set(prompts)) != len(prompts):
        raise ValueError('duplicate confirmation prompt')
    for row in confirmation:
        if code_answer(row.prompt) != row.answer:
            raise ValueError(f'incorrect confirmation answer key: {row.prompt}')
    categories = categorize(confirmation)
    for name, bucket in categories.items():
        if len(bucket) < MIN_CATEGORY_ITEMS:
            raise ValueError(f'thin confirmation category {name}: {len(bucket)}')
    return confirmation


def validate_code_confirmation(rows: tuple[Row, ...], lesson: Lesson, *,
                               exclude: tuple[Row, ...] | None = None) -> dict:
    """Fail closed on confirmation leakage, wrong labels or thin categories.

    Also fails closed when rows overlap the excluded examination (prompt
    level), which is how the F1 retention examination is kept disjoint from
    the 20261115 frozen confirmation.
    """
    prompts = [row.prompt for row in rows]
    if len(set(prompts)) != len(prompts):
        raise ValueError('duplicate confirmation prompt')
    if exclude is not None:
        excluded = {row.prompt for row in exclude}
        overlap = set(prompts) & excluded
        if overlap:
            raise ValueError(f'confirmation overlaps the excluded examination: {sorted(overlap)[:3]}')
    lesson_prompts = {row.prompt for split in (lesson.train, lesson.validation, lesson.exam)
                      for row in split}
    overlap = set(prompts) & lesson_prompts
    if overlap:
        raise ValueError(f'confirmation overlaps the lesson: {sorted(overlap)[:3]}')
    counts = {code: sum(1 for row in rows if row.answer == code) for code in GROUP_CODES}
    if min(counts.values()) < 0.2 * len(rows):
        raise ValueError(f'unbalanced confirmation answers: {counts}')
    for row in rows:
        if code_answer(row.prompt) != row.answer:
            raise ValueError(f'incorrect confirmation answer key: {row.prompt}')
    categories = categorize(rows)
    for name, bucket in categories.items():
        if len(bucket) < MIN_CATEGORY_ITEMS:
            raise ValueError(f'thin confirmation category {name}: {len(bucket)}')
    return {'items': len(rows),
            'sha256': digest(rows),
            'category_items': {name: len(bucket) for name, bucket in categories.items()},
            'answer_counts': counts}


def make_code_lesson(seed: int = 20261112) -> Lesson:
    """Teaching, public validation and the withheld examination of the F1 rule."""
    rng = random.Random(seed)
    used: set[str] = set()
    train = _teaching(rng, used)
    validation = _validation(rng, used)
    exam = _exam(rng, used)
    lesson = Lesson(LESSON_NAME, train, validation, exam,
                     'F1 input-dependent code rule on unfamiliar symbol combinations; '
                     'the answer is the learned code of the first symbol')
    validate_code_lesson(lesson)
    return lesson


def validate_code_lesson(lesson: Lesson) -> dict:
    """Fail closed on wrong labels, split leakage, thin categories or imbalance."""
    splits = {'train': lesson.train, 'validation': lesson.validation, 'exam': lesson.exam}
    for name, split in splits.items():
        if not split:
            raise ValueError(f'empty code split: {name}')
        if len({row.prompt for row in split}) != len(split):
            raise ValueError(f'duplicate code prompt in {name}')
        for row in split:
            if code_answer(row.prompt) != row.answer:
                raise ValueError(f'incorrect code answer key in {name}: {row.prompt}')
    prompts = {name: {row.prompt for row in split} for name, split in splits.items()}
    names = list(splits)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            if prompts[first] & prompts[second]:
                raise ValueError(f'code split overlap: {first}/{second}')
    first_symbols = {row.prompt[len(PROMPT_PREFIX)] for row in lesson.train}
    if first_symbols != set(ALPHABET):
        raise ValueError('code teaching set misses a symbol in the first position')
    categories = categorize(lesson.exam)
    for name, rows in categories.items():
        if len(rows) < MIN_CATEGORY_ITEMS:
            raise ValueError(f'thin examination category {name}: {len(rows)}')
        if len({row.prompt for row in rows}) != len(rows):
            raise ValueError(f'duplicate prompt in examination category {name}')
    for name, split in splits.items():
        counts = {code: sum(1 for row in split if row.answer == code) for code in GROUP_CODES}
        lowest = min(counts.values())
        if lowest < 0.2 * len(split):
            raise ValueError(f'unbalanced code answers in {name}: {counts}')
    return {'train': len(lesson.train), 'validation': len(lesson.validation),
            'exam': len(lesson.exam),
            'train_sha256': digest(lesson.train), 'validation_sha256': digest(lesson.validation),
            'exam_sha256': digest(lesson.exam),
            'category_items': {name: len(rows) for name, rows in categories.items()},
            'answer_counts': {name: {code: sum(1 for row in split if row.answer == code)
                                      for code in GROUP_CODES}
                              for name, split in splits.items()}}
