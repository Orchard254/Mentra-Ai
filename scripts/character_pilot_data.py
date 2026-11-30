"""Build the V1 character pilot dataset (Phases 1+2).

Produces rights-checked JSONL lesson records under
datasets/curricula/character_pilot/. No training, no model or checkpoint change.
Design: research/V1_CHARACTER_PILOT_PLAN.md.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_pilot'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-pilot'
STAGE = 'letters'

LOWERCASE = 'abcdefghijklmnopqrstuvwxyz'
UPPERCASE = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
PUNCTUATION = (' ', '.', ',', ':', '?', '!')

# Uncommon short sequences for transfer testing
UNCOMMON_SHORT = ('xz', 'qk', 'zq', 'jp', 'vw', 'yx', 'kq', 'wz', 'qp', 'jx')
UNCOMMON_MEDIUM = ('xqzm', 'kptv', 'wzjq', 'yvxp', 'qzkw', 'jxpm', 'vwyb', 'xzqk')
UNCOMMON_LONG = ('xqzmwk', 'kptvbn', 'wzjqyx', 'yvxpqz', 'qzkwmj', 'jxpmtv')


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_pilot/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_phase1() -> list[dict]:
    """Character foundations: individual characters."""
    rows = []
    idx = 0
    # Lowercase letters
    for ch in LOWERCASE:
        text = f'Write the lowercase letter {ch}.\n{ch}.'
        rows.append(make_doc(f'char-train-lower-{idx:03d}', text, 'train', 'foundations', f'char:lower:{ch}'))
        idx += 1
    # Uppercase letters
    for ch in UPPERCASE:
        text = f'Write the uppercase letter {ch}.\n{ch}.'
        rows.append(make_doc(f'char-train-upper-{idx:03d}', text, 'train', 'foundations', f'char:upper:{ch}'))
        idx += 1
    # Punctuation and space
    for ch in PUNCTUATION:
        display = 'space' if ch == ' ' else ch
        text = f'Write the character {display}.\n{ch}.'
        rows.append(make_doc(f'char-train-punct-{idx:03d}', text, 'train', 'foundations', f'char:punct:{display}'))
        idx += 1
    return rows


def build_phase2() -> list[dict]:
    """Character composition: sequences of varying length."""
    rows = []
    idx = 0
    rng = random.Random(42)

    # Common short sequences (2-3 chars) — real English fragments
    common_short = ['ab', 'an', 'at', 'be', 'by', 'do', 'go', 'he', 'if', 'in',
                    'is', 'it', 'me', 'my', 'no', 'of', 'on', 'or', 'so', 'to',
                    'up', 'us', 'we', 'abc', 'the', 'and', 'for', 'are', 'but',
                    'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our',
                    'out', 'day', 'get', 'has', 'him', 'his', 'how', 'man', 'new',
                    'now', 'old', 'see', 'two', 'way', 'who', 'boy', 'did', 'its',
                    'let', 'put', 'say', 'she', 'too', 'use']
    # Take 40 (deduplicate)
    seen = set()
    selected_short = []
    for s in common_short:
        if s not in seen:
            seen.add(s)
            selected_short.append(s)
    selected_short = selected_short[:40]

    # Add uncommon sequences to reach 40
    for s in UNCOMMON_SHORT:
        if len(selected_short) >= 40:
            break
        if s not in seen:
            seen.add(s)
            selected_short.append(s)

    for s in selected_short:
        text = f'Copy: {s}\n{s}.'
        rows.append(make_doc(f'char-train-short-{idx:03d}', text, 'train', 'composition', f'char:short:{s}'))
        idx += 1

    # Medium sequences (4-5 chars)
    common_medium = ['hello', 'world', 'teach', 'learn', 'build', 'think', 'write',
                     'read', 'speak', 'listen', 'watch', 'paint', 'drive', 'farm',
                     'play', 'walk', 'work', 'help', 'guard', 'mend', 'bake', 'ride',
                     'talk', 'sing', 'smile', 'sleep', 'catch', 'wait', 'wander']
    seen_m = set()
    selected_medium = []
    for s in common_medium:
        if s not in seen_m:
            seen_m.add(s)
            selected_medium.append(s)
    selected_medium = selected_medium[:20]

    for s in UNCOMMON_MEDIUM:
        if len(selected_medium) >= 30:
            break
        if s not in seen_m:
            seen_m.add(s)
            selected_medium.append(s)

    # Pad to 30 with invented
    while len(selected_medium) < 30:
        s = ''.join(rng.choice(LOWERCASE) for _ in range(rng.choice([4, 5])))
        if s not in seen_m:
            seen_m.add(s)
            selected_medium.append(s)

    for s in selected_medium[:30]:
        text = f'Copy: {s}\n{s}.'
        rows.append(make_doc(f'char-train-medium-{idx:03d}', text, 'train', 'composition', f'char:medium:{s}'))
        idx += 1

    # Long sequences (6-10 chars)
    common_long = ['teacher', 'building', 'learning', 'thinking', 'writing', 'reading',
                   'speaking', 'listening', 'interview', 'watching', 'painting', 'driving',
                   'farming']
    seen_l = set()
    selected_long = []
    for s in common_long:
        if s not in seen_l:
            seen_l.add(s)
            selected_long.append(s)
    selected_long = selected_long[:12]

    for s in UNCOMMON_LONG:
        if len(selected_long) >= 20:
            break
        if s not in seen_l:
            seen_l.add(s)
            selected_long.append(s)

    while len(selected_long) < 20:
        s = ''.join(rng.choice(LOWERCASE) for _ in range(rng.choice([6, 7, 8])))
        if s not in seen_l:
            seen_l.add(s)
            selected_long.append(s)

    for s in selected_long[:20]:
        text = f'Copy: {s}\n{s}.'
        rows.append(make_doc(f'char-train-long-{idx:03d}', text, 'train', 'composition', f'char:long:{s}'))
        idx += 1

    return rows


def build_development() -> list[dict]:
    """Held-out examples for transfer testing."""
    rows = []
    idx = 0
    rng = random.Random(1337)

    # Held-out short sequences (additional, to replace single-char category)
    extra_short = ['zy', 'hr', 'ts', 'nm', 'bg', 'fx', 'qy', 'ly', 'rx', 'tw']
    for s in extra_short[:10]:
        text = f'Copy: {s}\n{s}.'
        rows.append(make_doc(f'char-dev-single-{idx:03d}', text, 'development', 'composition', f'char:single:{s}'))
        idx += 1

    # Held-out short sequences (uncommon, not in training)
    held_short = ['xz', 'qk', 'zq', 'jp', 'vw', 'yx', 'kq', 'wz', 'qp', 'jx',
                  'qv', 'xw', 'vj', 'kp', 'mw', 'bz', 'fy', 'gn', 'cz', 'dw']
    for s in held_short[:20]:
        text = f'Copy: {s}\n{s}.'
        rows.append(make_doc(f'char-dev-short-{idx:03d}', text, 'development', 'composition', f'char:short:{s}'))
        idx += 1

    # Held-out medium sequences
    held_medium = ['abzx', 'qpmk', 'wvyc', 'jrxq', 'zmfp', 'tkbw', 'lyhd', 'cnsg',
                   'rvpe', 'ixdf', 'ouwa', 'gqtb', 'mnzj', 'syel', 'pkch']
    for s in held_medium[:15]:
        text = f'Copy: {s}\n{s}.'
        rows.append(make_doc(f'char-dev-medium-{idx:03d}', text, 'development', 'composition', f'char:medium:{s}'))
        idx += 1

    # Held-out long sequences
    held_long = ['abzxqp', 'qpmkwv', 'wvycjr', 'jrxqzm', 'zmfpkt', 'tkbwly',
                 'lyhdcn', 'cnsgrv', 'rvpeix', 'ixdfou']
    for s in held_long[:10]:
        text = f'Copy: {s}\n{s}.'
        rows.append(make_doc(f'char-dev-long-{idx:03d}', text, 'development', 'composition', f'char:long:{s}'))
        idx += 1

    return rows


def build_control(rows: list[dict]) -> list[dict]:
    """Memorization control: length-matched derangement of answers.

    Each prompt receives an incorrect answer of the same length as its
    original answer. No prompt retains its correct answer. This preserves
    the output-length distribution across arms so a performance difference
    cannot be attributed to answer-length confounding.

    Rows whose answer length has only one occurrence are excluded from the
    control dataset (no same-length wrong answer exists).
    """
    rng = random.Random(999)

    # Group row indices by answer length
    by_length: dict[int, list[int]] = {}
    answers_by_idx: list[str] = []
    newline = chr(10)
    for row in rows:
        lines = row['text'].split(newline)
        answer = lines[-1] if len(lines) > 1 else ''
        answers_by_idx.append(answer)
        by_length.setdefault(len(answer), []).append(len(answers_by_idx) - 1)

    # Find indices to exclude (length groups of size 1)
    excluded = set()
    for length, indices in by_length.items():
        if len(indices) < 2:
            excluded.update(indices)

    new_answers = list(answers_by_idx)

    # Derange within each length group of size >= 2
    for length, indices in sorted(by_length.items()):
        if len(indices) < 2:
            continue
        group_answers = [answers_by_idx[i] for i in indices]
        shuffled = group_answers[:]
        max_attempts = 1000
        for attempt in range(max_attempts):
            rng.shuffle(shuffled)
            if all(shuffled[j] != group_answers[j] for j in range(len(group_answers))):
                break
        else:
            raise ValueError(f'cannot derange answer group of length {length}')
        for j, idx in enumerate(indices):
            new_answers[idx] = shuffled[j]

    # Verify no included answer matches its original
    for i in range(len(rows)):
        if i in excluded:
            continue
        if answers_by_idx[i] == new_answers[i]:
            raise ValueError(
                f'row {i} retained its correct answer: {answers_by_idx[i]!r}')

    # Build control rows (excluding unique-length rows)
    control_rows = []
    for i, row in enumerate(rows):
        if i in excluded:
            continue
        newline = chr(10)
        lines = row['text'].split(newline)
        prompt = newline.join(lines[:-1])
        new_answer = new_answers[i]
        new_text = f'{prompt}{newline}{new_answer}'
        new_row = dict(row)
        new_row['text'] = new_text
        new_row['sha256'] = hashlib.sha256(new_text.encode()).hexdigest()
        new_row['id'] = row['id'].replace('char-train', 'char-ctrl')
        new_row['family'] = row['family'].replace('char:', 'ctrl:')
        new_row['storage_location'] = 'datasets/curricula/character_pilot_control/train.jsonl'
        control_rows.append(new_row)
    return control_rows


def write() -> dict[str, int]:
    OUT.mkdir(parents=True, exist_ok=True)
    train_rows = build_phase1() + build_phase2()
    dev_rows = build_development()

    # Write train
    (OUT / 'train.jsonl').write_text(
        '\n'.join(json.dumps(r, sort_keys=True) for r in train_rows) + '\n',
        encoding='utf-8')
    # Write development
    (OUT / 'development.jsonl').write_text(
        '\n'.join(json.dumps(r, sort_keys=True) for r in dev_rows) + '\n',
        encoding='utf-8')

    counts = {'train': len(train_rows), 'development': len(dev_rows)}

    # Write control (separate directory)
    ctrl_dir = ROOT / 'datasets/curricula/character_pilot_control'
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    ctrl_rows = build_control(train_rows)
    (ctrl_dir / 'train.jsonl').write_text(
        '\n'.join(json.dumps(r, sort_keys=True) for r in ctrl_rows) + '\n',
        encoding='utf-8')
    counts['control_train'] = len(ctrl_rows)

    return counts


if __name__ == '__main__':
    print(json.dumps(write(), sort_keys=True))
