"""Learning-readiness lesson: one small, verifiable, input-dependent mapping.

The readiness probe exists to validate the native training, scoring and verdict
harness *before* any relationship (K2) lesson is attempted. It is a prerequisite
diagnostic, not a curriculum skill: the mapping is a per-symbol successor rule
that is mechanically verifiable, contains no relational content and is taught,
validated and examined on disjoint string sets.

Nothing here is a claim of mastery. The labels come from one deterministic
oracle so a reviewer can recompute every answer without a model.
"""
from __future__ import annotations

import random

from .foundations import Lesson, Row, digest

ALPHABET = 'ABCDEFGHIJKLMNOP'
PROMPT_PREFIX = 'NEXT '
MAX_WORD_LENGTH = 2
# Structured teaching pairs first, then random pairs; splits never overlap.
STRUCTURED_PAIRS = 32
RANDOM_TEACHING_PAIRS = 32
VALIDATION_PAIRS = 32
EXAM_PAIRS = 64


def readiness_oracle(prompt: str) -> str:
    """Successor of every symbol in the operand; the only source of labels."""
    if not prompt.startswith(PROMPT_PREFIX) or not prompt.endswith('='):
        raise ValueError('invalid readiness prompt')
    word = prompt[len(PROMPT_PREFIX):-1]
    if not word or len(word) > MAX_WORD_LENGTH:
        raise ValueError('invalid readiness operand length')
    if any(symbol not in ALPHABET for symbol in word):
        raise ValueError('unknown readiness symbol')
    return ''.join(ALPHABET[(ALPHABET.index(symbol) + 1) % len(ALPHABET)] for symbol in word)


def readiness_prompt(word: str) -> str:
    """Prompt for a readiness operand; identical framing for teaching and exam."""
    if not word or len(word) > MAX_WORD_LENGTH:
        raise ValueError('invalid readiness word length')
    if any(symbol not in ALPHABET for symbol in word):
        raise ValueError('unknown readiness symbol')
    return f'{PROMPT_PREFIX}{word}='


def _structured_words() -> list[str]:
    """Operands that demonstrate every symbol in every position.

    Single-symbol operands and diagonal pairs show each symbol in both
    positions; successor pairs additionally show the wrap-around case, so the
    examination never asks for a rule the teaching set never demonstrated.
    """
    words = list(ALPHABET)
    words += [symbol + symbol for symbol in ALPHABET]
    words += [symbol + ALPHABET[(index + 1) % len(ALPHABET)]
              for index, symbol in enumerate(ALPHABET)]
    return words


def make_readiness_lesson(seed: int = 1701) -> Lesson:
    """Teaching, public validation and held-out examination splits of one mapping.

    The examination contains only strings that were never taught, so reproducing
    the teaching set can never pass it.
    """
    rng = random.Random(seed)
    pairs = [first + second for first in ALPHABET for second in ALPHABET]
    rng.shuffle(pairs)
    structured = _structured_words()
    reserved = set(structured)
    spare = [pair for pair in pairs if pair not in reserved]
    if len(spare) < RANDOM_TEACHING_PAIRS + VALIDATION_PAIRS + EXAM_PAIRS:
        raise ValueError('not enough readiness operands for the declared split sizes')
    teaching_words = structured + spare[:RANDOM_TEACHING_PAIRS]
    validation_words = spare[RANDOM_TEACHING_PAIRS:RANDOM_TEACHING_PAIRS + VALIDATION_PAIRS]
    exam_words = spare[RANDOM_TEACHING_PAIRS + VALIDATION_PAIRS:
                       RANDOM_TEACHING_PAIRS + VALIDATION_PAIRS + EXAM_PAIRS]
    rng.shuffle(teaching_words)
    rng.shuffle(validation_words)
    rng.shuffle(exam_words)
    lesson = Lesson(
        name='readiness',
        train=_rows(teaching_words),
        validation=_rows(validation_words),
        exam=_rows(exam_words),
        scope=('readiness probe: per-symbol successor rule on unseen string '
               'combinations; engineering diagnostic, not a curriculum skill'),
    )
    validate_readiness_lesson(lesson)
    return lesson


def _rows(words) -> tuple[Row, ...]:
    return tuple(Row(readiness_prompt(word), readiness_oracle(readiness_prompt(word)))
                 for word in words)


def validate_readiness_lesson(lesson: Lesson) -> dict:
    """Fail closed on wrong labels, split leakage or an undemonstrated rule."""
    splits = {'train': lesson.train, 'validation': lesson.validation, 'exam': lesson.exam}
    for name, split in splits.items():
        if not split:
            raise ValueError(f'empty readiness split: {name}')
        if len({row.prompt for row in split}) != len(split):
            raise ValueError(f'duplicate readiness prompt in {name}')
        for row in split:
            if readiness_oracle(row.prompt) != row.answer:
                raise ValueError(f'incorrect readiness answer key in {name}')
    prompts = {name: {row.prompt for row in split} for name, split in splits.items()}
    names = list(splits)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            if prompts[first] & prompts[second]:
                raise ValueError(f'readiness split overlap: {first}/{second}')
    positions: dict[int, set[str]] = {}
    for row in lesson.train:
        word = row.prompt[len(PROMPT_PREFIX):-1]
        for index, symbol in enumerate(word):
            positions.setdefault(index, set()).add(symbol)
    for index in (0, 1):
        if not set(ALPHABET) <= positions.get(index, set()):
            raise ValueError(f'readiness teaching set misses symbols in position {index}')
    for name, split in splits.items():
        for row in split:
            word = row.prompt[len(PROMPT_PREFIX):-1]
            if len(word) > MAX_WORD_LENGTH:
                raise ValueError(f'readiness operand exceeds the declared shape: {name}')
    return {'train': len(lesson.train), 'validation': len(lesson.validation),
            'exam': len(lesson.exam),
            'train_sha256': digest(lesson.train), 'validation_sha256': digest(lesson.validation),
            'exam_sha256': digest(lesson.exam),
            'symbols_per_position': {str(index): len(symbols)
                                     for index, symbols in sorted(positions.items())}}
