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


def prepare_scaffolds(history_paths, seed=7207):
    """Prepare a fixed-length scaffold; reserve operands unused in supplied history.

    Confirmation remains a local reservation, not an independently sealed exam.
    Callers must supply ALL prior teaching, diagnostic, validation and exam files.
    """
    from collections import Counter
    from pathlib import Path
    if not history_paths:
        raise ValueError('explicit complete historical inputs required')
    used = set()
    history_hashes = {}
    for path in history_paths:
        path = Path(path)
        raw = path.read_bytes()
        history_hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        for line in raw.decode().splitlines():
            entry = json.loads(line)
            prompt = entry['prompt']
            for token in prompt.removesuffix('=').split()[1:]:
                if len(token) == 3 and set(token) <= set(ALPHABET):
                    used.add(token)
    eligible = [''.join(x) for x in itertools.product(ALPHABET, repeat=3)
                if ''.join(x) not in used]
    rng = random.Random(seed)
    rng.shuffle(eligible)
    if len(eligible) < 1536:
        raise ValueError('not enough untouched operands for the frozen split sizes')
    pools = {'train': eligible[:1024], 'validation': eligible[1024:1280],
             'confirmation': eligible[1280:1536]}
    datasets, audit = {}, {}
    for split, pool in pools.items():
        allowed = set(pool)
        positive_count = 256 if split == 'train' else 64
        equal = [Row(f'SAME {a} {a}=', '1') for a in rng.sample(pool, positive_count)]
        negatives = {}
        for name, position in [('first',0),('middle',1),('last',2),('all',None)]:
            pairs = []
            for a in pool:
                if position is None:
                    partners = [b for b in pool if all(x != y for x,y in zip(a,b))]
                else:
                    partners = [a[:position]+c+a[position+1:] for c in ALPHABET
                                if c != a[position] and a[:position]+c+a[position+1:] in allowed]
                if partners:
                    pairs.append((a, rng.choice(partners)))
            rng.shuffle(pairs)
            if len(pairs) < positive_count:
                raise ValueError('insufficient position-balanced partner candidates')
            negatives[name] = pairs[:positive_count]
        # Whole equality balanced across labels and all four negative strata.
        combined = equal + [Row(f'SAME {a} {b}=', '0') for pairs in negatives.values()
                            for a,b in pairs[:positive_count//4]]
        rng.shuffle(combined)
        datasets[f'same/{split}'] = tuple(combined)
        for position, name in enumerate(('first','middle','last'), 1):
            positives = [Row(r.prompt.replace('SAME ',f'POS{position} ',1),'1') for r in equal]
            different = [Row(f'POS{position} {a} {b}=', '0') for a,b in negatives[name]]
            combined_position = positives + different
            rng.shuffle(combined_position)
            datasets[f'position{position}/{split}'] = tuple(combined_position)
        audit[split] = {'pool_size':len(pool), 'position_symbol_counts':{
            str(pos):dict(Counter(word[pos] for word in pool)) for pos in range(3)}}
    # Exhaustive finite prerequisites are deliberately reproduction checks.
    datasets['symbol/reproduction'] = tuple(Row(f'SAME {a} {b}=',str(int(a==b)))
                                            for a in ALPHABET for b in ALPHABET)
    datasets['combine/reproduction'] = tuple(Row('ALL '+' '.join(bits)+'=',
                                                str(int(all(x=='1' for x in bits))))
                                             for bits in itertools.product('01',repeat=3))
    for name, records in datasets.items():
        if len({r.prompt for r in records}) != len(records):
            raise ValueError(f'duplicate scaffold input: {name}')
        for row in records:
            if scaffold_answer(row.prompt) != row.answer:
                raise ValueError('incorrect scaffold label')
    return datasets, {'seed':seed, 'historical_sha256':history_hashes,
                      'excluded_operand_count':len(used), 'eligible_operand_count':len(eligible),
                      'pools':pools, 'symbol_frequencies':audit,
                      'split_sha256':{k:digest(v) for k,v in datasets.items()},
                      'status':'prepared_untrained_pending_independent_review'}


def scaffold_answer(prompt):
    """Verify teaching labels without a student model."""
    if not prompt.endswith('='):
        raise ValueError('missing answer delimiter')
    op, *parts = prompt[:-1].split()
    if op == 'ALL' and len(parts)==3 and all(x in ('0','1') for x in parts):
        return str(int(parts == ['1','1','1']))
    if op == 'SAME' and len(parts)==2:
        return str(int(parts[0] == parts[1]))
    if op in ('POS1','POS2','POS3') and len(parts)==2 and all(len(x)==3 for x in parts):
        index = int(op[-1])-1
        return str(int(parts[0][index] == parts[1][index]))
    raise ValueError('invalid scaffold operation')


def fresh_comparison_rows(excluded_operands, seed=9103):
    """Fresh public hard-negative teaching/validation; no confirmation access."""
    rng = random.Random(seed)
    eligible = [''.join(x) for x in itertools.product(ALPHABET, repeat=3)
                if ''.join(x) not in excluded_operands]
    rng.shuffle(eligible)
    if len(eligible) < 384:
        raise ValueError('insufficient fresh operands for disjoint public pools')
    pools = {'train': eligible[:256], 'validation': eligible[256:512]}
    splits = {}
    for name, pool in pools.items():
        count = 128 if name == 'train' else 64
        allowed = set(pool)
        examples = [Row(f'SAME {a} {a}=', '1') for a in rng.sample(pool, count)]
        for position in (0, 1, 2, None):
            pairs = []
            for a in pool:
                if position is None:
                    partners = [b for b in pool if all(x != y for x,y in zip(a,b))]
                else:
                    partners = [a[:position]+c+a[position+1:] for c in ALPHABET
                                if c != a[position] and a[:position]+c+a[position+1:] in allowed]
                if partners:
                    pairs.append((a, rng.choice(partners)))
            rng.shuffle(pairs)
            if len(pairs) < count//4:
                raise ValueError('insufficient fresh hard-negative pairs')
            examples += [Row(f'SAME {a} {b}=', '0') for a,b in pairs[:count//4]]
        rng.shuffle(examples)
        if len({r.prompt for r in examples}) != len(examples):
            raise ValueError('duplicate fresh example')
        if any(oracle(r.prompt) != r.answer for r in examples):
            raise ValueError('fresh answer key mismatch')
        splits[name] = tuple(examples)
    return splits, {'seed': seed, 'eligible_count': len(eligible), 'pools': pools,
                    'sha256': {k:digest(v) for k,v in splits.items()},
                    'status': 'public_data_prepared_not_trained'}


def positional_contrasts(records, position, seed=137):
    """Balanced selection contrasts: some positive pairs differ OFF the target.

    Whole-string equality must fail on these off-position positive examples.
    Historical POS data used only identical positives and target-only negatives.
    """
    if position not in (0, 1, 2):
        raise ValueError('position must be 0, 1 or 2')
    rng = random.Random(seed + position)
    equal, off_target, negative = [], [], []
    for row in records:
        a, b = row.prompt.removesuffix('=').split()[1:]
        if a == b:
            equal.append((a, b))
        elif a[position] == b[position]:
            off_target.append((a, b))
        else:
            negative.append((a, b))
    count = len(negative)
    if not count or count % 2 or min(len(equal), len(off_target)) < count//2:
        raise ValueError('insufficient off-position contrasts')
    positive = rng.sample(equal, count//2) + rng.sample(off_target, count//2)
    result = [Row(f'POS{position+1} {a} {b}=', '1') for a,b in positive]
    result += [Row(f'POS{position+1} {a} {b}=', '0') for a,b in negative]
    rng.shuffle(result)
    if any(scaffold_answer(r.prompt) != r.answer for r in result):
        raise ValueError('position contrast label mismatch')
    return tuple(result)


def operation_pair(prompt):
    """Operand pair of a comparison prompt (SAME or POS1/POS2/POS3)."""
    op, left, right = prompt[:-1].split()
    if op not in ('SAME', 'POS1', 'POS2', 'POS3'):
        raise ValueError('not a comparison prompt')
    return (left, right)


def routing_rows(same_rows, position_rows):
    """Twin groups of operand pairs that two operations label differently.

    For one operand pair, SAME asks "are the two strings identical?" and POSk
    asks "does position k match?". When the strings differ outside position k
    the two operations disagree: SAME says 0 and POSk says 1. The verified
    parent fails exactly this case, so each group carries BOTH labels for one
    operand pair and a batch can present the conflict side by side. The
    student then has to route on the operation prefix instead of on the
    operand content.

    Returns (rows, groups): every row of every group, and the groups as
    tuples of rows in a deterministic order.
    """
    same_by_pair = {}
    for row in same_rows:
        pair = operation_pair(row.prompt)
        if pair in same_by_pair:
            raise ValueError('duplicate operand pair in the SAME rows')
        same_by_pair[pair] = row
    groups = []
    members = {}
    for row in position_rows:
        partner = same_by_pair.get(operation_pair(row.prompt))
        if partner is None or partner.answer == row.answer:
            continue
        groups.append((partner, row))
        members[partner.prompt] = partner
        members[row.prompt] = row
    if not groups:
        raise ValueError('no conflicting operand pair found')
    for group in groups:
        if len({row.answer for row in group}) != 2:
            raise ValueError('a routing group must carry both labels')
    rows = tuple(members[prompt] for prompt in sorted(members))
    return rows, tuple(groups)
