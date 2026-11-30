"""Build the V1 character-case-convert-full dataset (multi-letter case conversion, full alphabet coverage).

Teaches Mentra to convert concatenated uppercase letters to lowercase and vice versa,
covering all 26 letters across group sizes 3-7. This builds character-case association
at the multi-character level, working toward full 26-letter generation.

Examples:
  "Write uppercase ABC in lowercase." → "abc"
  "What is the uppercase form of def?" → "DEF"
  "Convert GHIJKLM to lowercase." → "ghijklm"

Multiple training phrasings per direction so the model learns the case rule,
not one sentence structure.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_case_convert_full'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-case-convert-full'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Group sizes to test: 3 to 7 letters (concatenated, no commas)
# Based on findings: 3-7 letters works well, 8+ degrades
GROUP_SIZES = [3, 4, 5, 6, 7]

# All starting positions that fit within the alphabet
STARTS = list(range(0, len(LETTERS) - min(GROUP_SIZES) + 1))

# Training phrasings per direction (5 diverse phrasings)
TRAIN_TEMPLATES_UPPER_TO_LOWER = [
    'Convert uppercase {SEQ} to lowercase.',
    'What is the lowercase form of {SEQ}?',
    'Write {SEQ} in lowercase.',
    'Lowercase version of {SEQ}:',
    'Turn {SEQ} into lowercase:',
    'Change {SEQ} to lowercase letters.',
    'Give me the lowercase version of {SEQ}.',
]

TRAIN_TEMPLATES_LOWER_TO_UPPER = [
    'Convert lowercase {SEQ} to uppercase.',
    'What is the uppercase form of {SEQ}?',
    'Write {SEQ} in uppercase.',
    'Uppercase version of {SEQ}:',
    'Turn {SEQ} into uppercase:',
    'Change {SEQ} to uppercase letters.',
    'Give me the uppercase version of {SEQ}.',
]

# Held-out phrasings for transfer (unseen sentence structure)
HELDOUT_TEMPLATES_UPPER_TO_LOWER = [
    'Give me the lowercase letters for {SEQ}.',
]

HELDOUT_TEMPLATES_LOWER_TO_UPPER = [
    'Give me the uppercase letters for {SEQ}.',
]


def _make_seq(start: int, count: int, uppercase: bool) -> tuple[str, str]:
    """Build a concatenated letter sequence and its case-converted answer."""
    letters = LETTERS[start:start + count]
    if uppercase:
        src = ''.join(l.upper() for l in letters)
        ans = ''.join(letters)
    else:
        src = ''.join(letters)
        ans = ''.join(l.upper() for l in letters)
    return src, ans


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_case_convert_full/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training() -> list[dict]:
    """Build training rows with multiple phrasings per direction and group size.

    Covers all starting positions for each group size, ensuring every letter
    appears in multiple contexts. Uses 5-7 phrasings per direction per group
    for strong learning signal.

    Total: sum over group_sizes of (num_starts * reps * 2 directions)
    """
    rows = []
    idx = 0
    reps_by_size = {3: 5, 4: 6, 5: 7, 6: 6, 7: 5}

    for group_size in GROUP_SIZES:
        reps = reps_by_size[group_size]
        for start in STARTS:
            if start + group_size > len(LETTERS):
                continue
            # Uppercase → lowercase × reps phrasings
            for template_idx in range(reps):
                src, ans = _make_seq(start, group_size, uppercase=True)
                template = TRAIN_TEMPLATES_UPPER_TO_LOWER[template_idx % len(TRAIN_TEMPLATES_UPPER_TO_LOWER)]
                instruction = template.format(SEQ=src)
                text = f'{instruction}\n{ans}'
                rows.append(make_doc(
                    f'char-concat-full-train-upper-{start}-{group_size}-{idx:03d}',
                    text, 'train', 'character-generation',
                    f'char:concat-full:{group_size}:{start}',
                ))
                idx += 1
            # Lowercase → uppercase × reps phrasings
            for template_idx in range(reps):
                src, ans = _make_seq(start, group_size, uppercase=False)
                template = TRAIN_TEMPLATES_LOWER_TO_UPPER[template_idx % len(TRAIN_TEMPLATES_LOWER_TO_UPPER)]
                instruction = template.format(SEQ=src)
                text = f'{instruction}\n{ans}'
                rows.append(make_doc(
                    f'char-concat-full-train-lower-{start}-{group_size}-{idx:03d}',
                    text, 'train', 'character-generation',
                    f'char:concat-full:{group_size}:{start}',
                ))
                idx += 1
    return rows


def build_development() -> list[dict]:
    """Build development rows: same groups, unseen phrasing for transfer testing."""
    rows = []
    idx = 0
    for group_size in GROUP_SIZES:
        for start in STARTS:
            if start + group_size > len(LETTERS):
                continue
            # Uppercase → lowercase (held-out phrasing)
            src, ans = _make_seq(start, group_size, uppercase=True)
            instruction = HELDOUT_TEMPLATES_UPPER_TO_LOWER[0].format(SEQ=src)
            text = f'{instruction}\n{ans}'
            rows.append(make_doc(
                f'char-concat-full-dev-upper-{start}-{group_size}-{idx:03d}',
                text, 'development', 'character-generation',
                f'char:concat-full:{group_size}:{start}',
            ))
            idx += 1
            # Lowercase → uppercase (held-out phrasing)
            src, ans = _make_seq(start, group_size, uppercase=False)
            instruction = HELDOUT_TEMPLATES_LOWER_TO_UPPER[0].format(SEQ=src)
            text = f'{instruction}\n{ans}'
            rows.append(make_doc(
                f'char-concat-full-dev-lower-{start}-{group_size}-{idx:03d}',
                text, 'development', 'character-generation',
                f'char:concat-full:{group_size}:{start}',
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
