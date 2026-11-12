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


def make_comparison_repair(seed=2917):
    """Balanced equality with controlled first/middle/last/all-position negatives.

    All operands have length three, so no prompt duplicates an exposed earlier
    two-character comparison exam. Operand sets are disjoint across all splits.
    """
    rng = random.Random(seed)
    operands = [''.join(x) for x in itertools.product(ALPHABET, repeat=3)]
    rng.shuffle(operands)
    pools = [operands[:2048], operands[2048:3072], operands[3072:]]
    categories = ('first', 'middle', 'last', 'all')
    def split(pool, count):
        allowed = set(pool)
        positives = [Row(f'SAME {a} {a}=', '1') for a in rng.sample(pool, count)]
        negatives = []
        used = set()
        for category in categories:
            candidates = []
            for a in pool:
                for b in pool:
                    changed = tuple(i for i in range(3) if a[i] != b[i])
                    wanted = {'first': (0,), 'middle': (1,), 'last': (2,), 'all': (0, 1, 2)}[category]
                    if changed == wanted:
                        candidates.append((a, b))
                        # One varied partner per anchor bounds generation cost.
                        break
            rng.shuffle(candidates)
            chosen = candidates[:count // 4]
            if len(chosen) != count // 4:
                raise ValueError('insufficient stratified comparison examples')
            for a, b in chosen:
                assert a in allowed and b in allowed
                if (a, b) in used:
                    raise ValueError('duplicate negative')
                used.add((a, b))
                negatives.append(Row(f'SAME {a} {b}=', '0'))
        result = positives + negatives
        rng.shuffle(result)
        return tuple(result)
    lesson = Lesson('same', split(pools[0], 256), split(pools[1], 64), split(pools[2], 128),
                    'length-3 equality with disjoint operands and stratified negative positions')
    validate_lessons((lesson,))
    return lesson
