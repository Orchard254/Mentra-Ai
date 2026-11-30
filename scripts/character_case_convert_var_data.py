"""Build the V1 character-case-convert-var dataset (varying token counts).

Teaches Mentra to convert groups of consecutive letters between cases,
varying the number of tokens from 1 to 5:
  "A" → "a"           (1 token output)
  "A, B" → "a, b"     (~3 tokens)
  "A, B, C" → "a, b, c" (~5 tokens)
  "A, B, C, D" → "a, b, c, d" (~7 tokens)
  "A, B, C, D, E" → "a, b, c, d, e" (~9 tokens)

Tests where the byte-level generation ceiling falls.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_case_convert_var'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-case-convert-var'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Group sizes to test: 1 to 5 consecutive letters
GROUP_SIZES = [1, 2, 3, 4, 5]

# Starts for each group size (cover different alphabet positions)
STARTS = [0, 5, 10, 15, 20]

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


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_case_convert_var/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training() -> list[dict]:
    """Build training rows with multiple phrasings per direction and group size."""
    rows = []
    idx = 0
    for group_size in GROUP_SIZES:
        for start in STARTS:
            if start + group_size > len(LETTERS):
                continue
            # Uppercase → lowercase × 5 phrasings
            for template in TRAIN_TEMPLATES_UPPER_TO_LOWER:
                src, ans = _make_seq(start, group_size, uppercase=True)
                instruction = template.format(SEQ=src)
                text = f'{instruction}\n{ans}'
                rows.append(make_doc(
                    f'char-conv-var-train-upper-{start}-{group_size}-{idx:03d}',
                    text, 'train', 'character-generation',
                    f'char:convvar:{group_size}:{start}',
                ))
                idx += 1
            # Lowercase → uppercase × 5 phrasings
            for template in TRAIN_TEMPLATES_LOWER_TO_UPPER:
                src, ans = _make_seq(start, group_size, uppercase=False)
                instruction = template.format(SEQ=src)
                text = f'{instruction}\n{ans}'
                rows.append(make_doc(
                    f'char-conv-var-train-lower-{start}-{group_size}-{idx:03d}',
                    text, 'train', 'character-generation',
                    f'char:convvar:{group_size}:{start}',
                ))
                idx += 1
    return rows


def build_development() -> list[dict]:
    """Build development rows: same groups, unseen phrasing."""
    rows = []
    idx = 0
    for group_size in GROUP_SIZES:
        for start in STARTS:
            if start + group_size > len(LETTERS):
                continue
            # Uppercase → lowercase
            src, ans = _make_seq(start, group_size, uppercase=True)
            instruction = HELDOUT_TEMPLATES_UPPER_TO_LOWER[0].format(SEQ=src)
            text = f'{instruction}\n{ans}'
            rows.append(make_doc(
                f'char-conv-var-dev-upper-{start}-{group_size}-{idx:03d}',
                text, 'development', 'character-generation',
                f'char:convvar:{group_size}:{start}',
            ))
            idx += 1
            # Lowercase → uppercase
            src, ans = _make_seq(start, group_size, uppercase=False)
            instruction = HELDOUT_TEMPLATES_LOWER_TO_UPPER[0].format(SEQ=src)
            text = f'{instruction}\n{ans}'
            rows.append(make_doc(
                f'char-conv-var-dev-lower-{start}-{group_size}-{idx:03d}',
                text, 'development', 'character-generation',
                f'char:convvar:{group_size}:{start}',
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
