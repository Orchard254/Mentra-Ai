"""Deterministic original symbolic lessons with explicit split ownership."""
import hashlib
import itertools
import json
import random
from dataclasses import dataclass

ALPHABET = 'ABCDEFGHIJKLMNOP'


@dataclass(frozen=True)
class Row:
    prompt: str
    answer: str


@dataclass(frozen=True)
class Lesson:
    name: str
    train: tuple[Row, ...]
    validation: tuple[Row, ...]
    exam: tuple[Row, ...]
    scope: str


def oracle(prompt: str) -> str:
    if prompt == 'START=':
        return 'A'
    op, body = prompt[:-1].split(' ', 1)
    if not prompt.endswith('='):
        raise ValueError('missing answer delimiter')
    if op == 'MAP' and body in ('A', 'B'):
        return '1' if body == 'A' else '0'
    if op == 'COPY' and body and all(x in ALPHABET for x in body):
        return body
    if op == 'SAME':
        a, b = body.split(' ')
        if not a or not b or any(x not in ALPHABET for x in a + b):
            raise ValueError('invalid operands')
        return str(int(a == b))
    raise ValueError('unknown operation')


def rows(prompts):
    return tuple(Row(p, oracle(p)) for p in prompts)


def digest(records) -> str:
    raw = json.dumps([(r.prompt, r.answer) for r in records], ensure_ascii=True).encode()
    return hashlib.sha256(raw).hexdigest()


def _comparison(operands, rng):
    # Each operand participates once in equality and once in inequality.
    other = operands[1:] + operands[:1]
    prompts = [f'SAME {a} {a}=' for a in operands]
    prompts += [f'SAME {a} {b}=' for a, b in zip(operands, other)]
    rng.shuffle(prompts)
    return rows(prompts)


def make_lessons(seed: int = 1701) -> tuple[Lesson, ...]:
    rng = random.Random(seed)
    sanity = rows(['START=', 'MAP A=', 'MAP B='])
    symbols = rows([f'COPY {c}=' for c in ALPHABET])
    sequences = [''.join(x) for n in (2, 3) for x in itertools.product(ALPHABET, repeat=n)]
    rng.shuffle(sequences)
    copied = rows([f'COPY {s}=' for s in sequences[:896]])
    # SAME uses disjoint two-character operands across splits. Familiar constituent bytes;
    # these are unseen operand strings within SAME, not wholly unseen byte tokens.
    operands = [''.join(x) for x in itertools.product(ALPHABET, repeat=2)]
    rng.shuffle(operands)
    return (
        Lesson('engine', sanity, sanity, sanity, 'seen-example engineering check; no generalization claim'),
        Lesson('copy_symbol', symbols, symbols, symbols, 'seen-symbol reproduction; no unseen-symbol claim'),
        Lesson('copy_sequence', copied[:512], copied[512:640], copied[640:896],
               'unseen length-2/3 combinations of familiar single-byte symbols'),
        Lesson('same', _comparison(operands[:128], rng), _comparison(operands[128:192], rng),
               _comparison(operands[192:], rng),
               'balanced equality on disjoint two-symbol operands; familiar constituent bytes'),
    )


def validate_lessons(lessons):
    for lesson in lessons:
        for split in (lesson.train, lesson.validation, lesson.exam):
            if not split or len({r.prompt for r in split}) != len(split):
                raise ValueError('empty split or duplicate input')
            if any(oracle(r.prompt) != r.answer for r in split):
                raise ValueError('incorrect answer key')
        if lesson.name not in ('engine', 'copy_symbol'):
            sets = [{r.prompt for r in s} for s in (lesson.train, lesson.validation, lesson.exam)]
            if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
                raise ValueError('split overlap')
