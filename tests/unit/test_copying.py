"""F2 copying lesson: feasibility, uniqueness and disjointness audit (PR #81, finding B2).

The original F2 preregistration demanded 160 distinct fresh length-1 COPY
prompts per examination. The alphabet holds only 16 length-1 and 256
length-2 sequences - mathematically impossible. These tests pin the corrected
design: lengths 3-6 everywhere, examinations of 8 categories x 200 fresh
items, all splits pairwise disjoint, every category at or above the
128-item floor, and the ``uniform`` category documented as dropped.

No training budget may be spent until this file passes.
"""
import pytest

from mentra.data import copying
from mentra.data.copying import (ALPHABET, EXAM_CATEGORIES, EXAM_PER_CATEGORY,
                                 LENGTHS, MIN_CATEGORY_ITEMS, audit_pool_counts,
                                 categorize, copy_answer, copy_prompt,
                                 make_copy_confirmation, make_copy_lesson,
                                 validate_copy_confirmation, validate_copy_lesson)
from mentra.data.foundations import Lesson


def test_pool_audit_is_exact():
    counts = audit_pool_counts()
    assert counts['length'] == {'1': 16, '2': 256, '3': 4096, '4': 65536,
                                '5': 1048576, '6': 16777216}
    assert counts['length_3_to_6'] == 17895424
    assert counts['shape:all_unique'] == {'3': 3360, '4': 43680, '5': 524160,
                                          '6': 5765760, 'total': 6336960}
    assert counts['shape:contains_repeat'] == {'3': 736, '4': 21856, '5': 524416,
                                               '6': 11011456, 'total': 11558464}
    assert counts['shape:first_eq_last'] == {'3': 256, '4': 4096, '5': 65536,
                                             '6': 1048576, 'total': 1118464}
    assert counts['shape:adjacent_double'] == {'3': 496, '4': 11536, '5': 238576,
                                               '6': 4627216, 'total': 4877824}
    # Lengths 1-2 cannot supply one examination category, let alone two.
    assert counts['length']['1'] < EXAM_PER_CATEGORY
    assert counts['length']['2'] < 2 * EXAM_PER_CATEGORY
    # The uniform structural category was dropped: 64 sequences cannot fill
    # even one 128-item floor across lengths 3-6.
    assert counts['uniform_3_to_6'] == 64 < MIN_CATEGORY_ITEMS


def test_pool_audit_matches_exhaustive_enumeration_at_length3():
    from itertools import product
    sequences = [''.join(combo) for combo in product(ALPHABET, repeat=3)]
    assert sum(1 for s in sequences if copying.is_all_unique(s)) == 3360
    assert sum(1 for s in sequences if copying.contains_repeat(s)) == 736
    assert sum(1 for s in sequences if copying.first_eq_last(s)) == 256
    assert sum(1 for s in sequences if copying.adjacent_double(s)) == 496


def test_every_examination_category_is_feasible_for_both_examinations():
    counts = audit_pool_counts()
    needed = 2 * EXAM_PER_CATEGORY  # one development examination + one confirmation
    for n in LENGTHS:
        # Teaching and validation draw from the same per-length pool.
        assert counts['length'][str(n)] >= needed + 160
    for name in copying.COPY_SHAPE_CATEGORIES:
        assert counts[name]['total'] >= needed + 160


def test_examination_lengths_are_3_to_6_only():
    assert LENGTHS == (3, 4, 5, 6)
    lesson = make_copy_lesson()
    for split in (lesson.train, lesson.validation, lesson.exam):
        assert all(len(row.prompt[len(copying.PROMPT_PREFIX):-1]) in LENGTHS
                   for row in split)


def test_lesson_builds_sizes_deterministically_and_disjointly():
    first = make_copy_lesson()
    second = make_copy_lesson()
    assert first.train == second.train and first.exam == second.exam
    assert len(first.train) == 384 and len(first.validation) == 256
    assert len(first.exam) == 8 * EXAM_PER_CATEGORY == 1600
    train = {row.prompt for row in first.train}
    validation = {row.prompt for row in first.validation}
    exam = {row.prompt for row in first.exam}
    assert not train & validation and not train & exam and not validation & exam
    for row in first.train + first.validation + first.exam:
        assert copy_answer(row.prompt) == row.answer


def test_examination_categories_all_meet_the_floor():
    exam = make_copy_lesson().exam
    categories = categorize(exam)
    assert set(categories) == set(EXAM_CATEGORIES)
    for name, bucket in categories.items():
        assert len(bucket) >= EXAM_PER_CATEGORY, name
    lengths = [len(row.prompt) - len(copying.PROMPT_PREFIX) - 1 for row in exam]
    assert min(lengths) == 3 and max(lengths) == 6


def test_teaching_covers_every_first_position_symbol_at_every_length():
    lesson = make_copy_lesson()
    for n in LENGTHS:
        first_symbols = {row.prompt[len(copying.PROMPT_PREFIX)]
                         for row in lesson.train
                         if len(row.prompt) - len(copying.PROMPT_PREFIX) - 1 == n}
        assert first_symbols == set(ALPHABET)
    # Varied shapes appear in teaching, not only in examinations.
    sequences = [row.prompt[len(copying.PROMPT_PREFIX):-1] for row in lesson.train]
    assert any(copying.is_all_unique(s) for s in sequences)
    assert any(copying.first_eq_last(s) for s in sequences)
    assert any(copying.adjacent_double(s) for s in sequences)
    assert any(copying.contains_repeat(s) for s in sequences)


def test_confirmation_examination_is_fresh_disjoint_and_complete():
    lesson = make_copy_lesson()
    confirmation = make_copy_confirmation(lesson)
    report = validate_copy_confirmation(confirmation, lesson)
    assert report['items'] == 1600
    lesson_prompts = {row.prompt for split in (lesson.train, lesson.validation, lesson.exam)
                      for row in split}
    assert not {row.prompt for row in confirmation} & lesson_prompts
    assert len({row.prompt for row in confirmation}) == len(confirmation)
    for name, bucket in categorize(confirmation).items():
        assert len(bucket) >= MIN_CATEGORY_ITEMS, name


def test_confirmation_reuses_no_lesson_prompt():
    lesson = make_copy_lesson()
    confirmation = make_copy_confirmation(lesson, seed=20261123)
    # A tampered confirmation that smuggles in a lesson prompt fails closed.
    leaked = tuple(list(confirmation[:-1]) + [lesson.exam[0]])
    with pytest.raises(ValueError, match='overlap'):
        validate_copy_confirmation(leaked, lesson)


def test_validate_lesson_fails_closed_on_duplicates_and_overlap():
    lesson = make_copy_lesson()
    duplicated = Lesson(lesson.name, lesson.train, lesson.validation,
                        lesson.exam + (lesson.exam[0],), lesson.scope)
    with pytest.raises(ValueError, match='duplicate'):
        validate_copy_lesson(duplicated)
    overlapping = Lesson(lesson.name, lesson.train + (lesson.exam[0],),
                         lesson.validation, lesson.exam, lesson.scope)
    with pytest.raises(ValueError, match='overlap'):
        validate_copy_lesson(overlapping)


def test_thin_examination_category_fails_closed():
    lesson = make_copy_lesson()
    # Remove every length-6 item: the 'length:6' bucket drops far below the floor.
    starved_exam = tuple(row for row in lesson.exam
                         if len(row.prompt) - len(copying.PROMPT_PREFIX) - 1 != 6)
    starved = Lesson(lesson.name, lesson.train, lesson.validation, starved_exam, lesson.scope)
    with pytest.raises(ValueError, match='thin'):
        validate_copy_lesson(starved)


def test_answer_key_is_recomputed_and_malformed_prompts_are_rejected():
    assert copy_answer(copy_prompt('ABCD')) == 'ABCD'
    for bad in ('COPY A=', 'COPY AB=', 'COPY ABCDEFG=', 'COPY AB!D=', 'COPY =',
                'SAME ABCD=', 'COPY ABCD'):
        with pytest.raises(ValueError):
            copy_answer(bad)
    with pytest.raises(ValueError):
        copy_prompt('AB')
    with pytest.raises(ValueError):
        copy_prompt('AB!D')
