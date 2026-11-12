"""F1 code lesson: oracle-verified labels, disjoint splits, exam categories."""
from collections import Counter

from mentra.data.codes import (ALPHABET, EXAM_CATEGORIES, GROUP_CODES,
                                categorize, code_answer, code_prompt, make_code_lesson,
                                validate_code_lesson)


def test_code_lesson_splits_are_disjoint_verified_and_categorised():
    lesson = make_code_lesson()
    audit = validate_code_lesson(lesson)
    assert audit['train'] > 0 and audit['validation'] > 0 and audit['exam'] > 0
    splits = {'train': lesson.train, 'validation': lesson.validation, 'exam': lesson.exam}
    prompts = {name: {row.prompt for row in split} for name, split in splits.items()}
    for first in splits:
        for second in splits:
            if first < second:
                assert not (prompts[first] & prompts[second])
    for split in splits.values():
        for row in split:
            assert code_answer(row.prompt) == row.answer
    categories = categorize(lesson.exam)
    for name, rows in categories.items():
        assert len(rows) >= 128, (name, len(rows))
    assert set(categories) == set(EXAM_CATEGORIES)


def test_code_answer_is_the_first_symbol_and_outside_the_input_alphabet():
    assert set(''.join(GROUP_CODES)).isdisjoint(set(ALPHABET))
    for prompt in ('CODE A=', 'CODE B=', 'CODE C=', 'CODE D='):
        answer = code_answer(prompt)
        assert len(answer) == 1 and answer in GROUP_CODES
    assert code_answer('CODE AP=') == code_answer('CODE A=')
    assert code_answer(code_prompt('MN')) == code_answer(code_prompt('M'))


def test_code_categories_defeat_shortcut_answers():
    """Each structure category is the one a shortcut cannot pass."""
    from mentra.data.codes import operand_groups
    from collections import Counter as GroupCounter
    lesson = make_code_lesson()
    categories = categorize(lesson.exam)
    uniform = categories['structure:uniform_group']
    mixed = categories['structure:mixed_groups']
    minority = categories['structure:first_is_minority']
    first_not_smallest = categories['structure:first_not_smallest']

    def operand(row):
        return row.prompt[len('CODE '):-1]

    assert uniform and mixed
    for row in uniform:
        groups = operand_groups(operand(row))
        assert set(groups) == {groups[0]}
    for row in mixed:
        groups = operand_groups(operand(row))
        assert len(set(groups)) >= 2
    for row in minority:
        groups = operand_groups(operand(row))
        assert GroupCounter(groups)[groups[0]] == 1
    for row in first_not_smallest:
        assert operand(row)[0] != min(operand(row))


def test_code_answer_counts_are_balanced_in_every_split():
    lesson = make_code_lesson()
    for name, split in (('train', lesson.train), ('validation', lesson.validation),
                        ('exam', lesson.exam)):
        counts = Counter(row.answer for row in split)
        assert set(counts) == set(GROUP_CODES)
        assert min(counts.values()) >= 0.2 * len(split)


def test_code_lesson_is_deterministic_and_rejects_tampered_labels():
    first = make_code_lesson(seed=20261112)
    second = make_code_lesson(seed=20261112)
    assert (first.train, first.validation, first.exam) == (second.train, second.validation, second.exam)
    tampered = list(first.train)
    row = tampered[0]
    tampered[0] = type(row)(row.prompt, 'T' if row.answer != 'T' else 'Q')
    from mentra.data.codes import Lesson, validate_code_lesson as validate
    try:
        validate(Lesson('code', tuple(tampered), first.validation, first.exam, 'test'))
    except ValueError:
        pass
    else:
        raise AssertionError('tampered labels must fail validation')


def test_code_first_position_covers_whole_alphabet():
    from mentra.data.codes import PROMPT_PREFIX
    lesson = make_code_lesson()
    first_symbols = {row.prompt[len(PROMPT_PREFIX)] for row in lesson.train}
    assert first_symbols == set(ALPHABET)


def test_code_confirmation_default_regenerates_the_frozen_items_exactly():
    """Byte-identical regeneration of the 20261115 frozen confirmation.

    The F1 frozen confirmation protocol pins the item digest; extending the
    generator must not perturb it when ``exclude`` is omitted.
    """
    from mentra.data.codes import make_code_confirmation, validate_code_confirmation
    from mentra.data.foundations import digest
    lesson = make_code_lesson(seed=20261112)
    confirmation = make_code_confirmation(lesson, seed=20261115)
    assert digest(confirmation) == '142982232f1f9932cedc4393d87b3c212685836353f3e46ca14c178002c26f56'
    audit = validate_code_confirmation(confirmation, lesson)
    assert audit['items'] == 1120


def test_code_confirmation_exclude_keeps_two_examinations_disjoint():
    from mentra.data.codes import make_code_confirmation, validate_code_confirmation
    lesson = make_code_lesson(seed=20261112)
    frozen = make_code_confirmation(lesson, seed=20261115)
    fresh = make_code_confirmation(lesson, seed=20261124, exclude=frozen)
    prompts = {row.prompt for row in fresh}
    assert not (prompts & {row.prompt for row in frozen})
    audit = validate_code_confirmation(fresh, lesson, exclude=frozen)
    assert audit['items'] == 1120
    for name, bucket in audit['category_items'].items():
        assert bucket >= 128, (name, bucket)


def test_validate_code_confirmation_exclude_fails_closed():
    from mentra.data.codes import make_code_confirmation, validate_code_confirmation
    from mentra.data.foundations import Row
    lesson = make_code_lesson(seed=20261112)
    frozen = make_code_confirmation(lesson, seed=20261115)
    fresh = list(make_code_confirmation(lesson, seed=20261124, exclude=frozen))
    fresh[10] = Row(frozen[0].prompt, frozen[0].answer) if False else frozen[0]
    try:
        validate_code_confirmation(tuple(fresh), lesson, exclude=frozen)
    except ValueError:
        pass
    else:
        raise AssertionError('an excluded-examination item must fail validation')
