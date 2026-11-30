"""Build the V1 character-case-conversion-multi dataset (A,B,C → a,b,c).

Teaches Mentra to convert multiple uppercase letters to their lowercase
equivalents, and vice versa:
  "A, B, C" → "a, b, c"
  "a, b, c" → "A, B, C"

Multiple training phrasings per direction so the model learns the case
conversion rule across multiple letters at once.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_case_convert_multi'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-case-convert-multi'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Groups of consecutive letters: (start, count)
GROUPS = [
    (0, 3),   # a, b, c
    (3, 3),   # d, e, f
    (6, 3),   # g, h, i
    (9, 3),   # j, k, l
    (12, 3),  # m, n, o
    (15, 3),  # p, q, r
    (18, 3),  # s, t, u
    (21, 5),  # v, w, x, y, z
]


def _make_seq(start: int, count: int, uppercase: bool) -> tuple[str, str]:
    """Build a comma-separated letter sequence and its case-converted answer."""
    letters = LETTERS[start:start + count]
    if uppercase:
        src = ', '.join(l.upper() for l in letters)
        ans = ', '.join(letters)
    else:
        src = ', '.join(letters)
        ans = ', '.join(l.upper() for l in letters)
    return src, ans


# Training phrasings per direction (5 diverse phrasings)
TRAIN_TEMPLATES_UPPER_TO_LOWER = [
    'Convert uppercase {SEQ} to lowercase.',
    'What is the lowercase form of {SEQ}?',
    'Write {SEQ} in lowercase.',
    'Lowercase version of {SEQ}:',
    'Turn {SEQ} into lowercase:',
]

TRAIN_TEMPLATES_LOWER_TO_UPPER = [
    'Convert lowercase {SEQ} to uppercase.',
    'What is the uppercase form of {SEQ}?',
    'Write {SEQ} in uppercase.',
    'Uppercase version of {SEQ}:',
    'Turn {SEQ} into uppercase:',
]

# Held-out phrasings for transfer
HELDOUT_TEMPLATES_UPPER_TO_LOWER = [
    'Give me the lowercase letters for {SEQ}.',
]

HELDOUT_TEMPLATES_LOWER_TO_UPPER = [
    'Give me the uppercase letters for {SEQ}.',
]


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_case_convert_multi/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training() -> list[dict]:
    """Build training rows with multiple phrasings per direction."""
    rows = []
    idx = 0
    for start, count in GROUPS:
        # Uppercase → lowercase × 5 phrasings
        for template in TRAIN_TEMPLATES_UPPER_TO_LOWER:
            src, ans = _make_seq(start, count, uppercase=True)
            instruction = template.format(SEQ=src)
            text = f'{instruction}\n{ans}'
            rows.append(make_doc(
                f'char-conv-multi-train-upper-{start}-{count}-{idx:03d}',
                text, 'train', 'character-generation', f'char:convmulti:{start}:{count}',
            ))
            idx += 1
        # Lowercase → uppercase × 5 phrasings
        for template in TRAIN_TEMPLATES_LOWER_TO_UPPER:
            src, ans = _make_seq(start, count, uppercase=False)
            instruction = template.format(SEQ=src)
            text = f'{instruction}\n{ans}'
            rows.append(make_doc(
                f'char-conv-multi-train-lower-{start}-{count}-{idx:03d}',
                text, 'train', 'character-generation', f'char:convmulti:{start}:{count}',
            ))
            idx += 1
    return rows


def build_development() -> list[dict]:
    """Build development rows: same groups, unseen phrasing."""
    rows = []
    idx = 0
    for start, count in GROUPS:
        # Uppercase → lowercase
        src, ans = _make_seq(start, count, uppercase=True)
        instruction = HELDOUT_TEMPLATES_UPPER_TO_LOWER[0].format(SEQ=src)
        text = f'{instruction}\n{ans}'
        rows.append(make_doc(
            f'char-conv-multi-dev-upper-{start}-{count}-{idx:03d}',
            text, 'development', 'character-generation', f'char:convmulti:{start}:{count}',
        ))
        idx += 1
        # Lowercase → uppercase
        src, ans = _make_seq(start, count, uppercase=False)
        instruction = HELDOUT_TEMPLATES_LOWER_TO_UPPER[0].format(SEQ=src)
        text = f'{instruction}\n{ans}'
        rows.append(make_doc(
            f'char-conv-multi-dev-lower-{start}-{count}-{idx:03d}',
            text, 'development', 'character-generation', f'char:convmulti:{start}:{count}',
        ))
        idx += 1
    return rows


def write() -> dict[str, int]:
    OUT.mkdir(parents=True, exist_ok=True)
    train_rows = build_training()
    dev_rows = build_development()

    (OUT / 'train.jsonl').write_text(
        '\n'.join(json.dumps(r, sort_keys=True) for r in train_rows) + '\n',
        encoding='utf-8')
    (OUT / 'development.jsonl').write_text(
        '\n'.join(json.dumps(r, sort_keys=True) for r in dev_rows) + '\n',
        encoding='utf-8')

    counts = {
        'train': len(train_rows),
        'development': len(dev_rows),
    }
    return counts


if __name__ == '__main__':
    print(json.dumps(write(), sort_keys=True))
