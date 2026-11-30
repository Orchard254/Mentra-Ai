"""Build the V1 character-case-conversion dataset (uppercase↔lowercase matching).

Teaches Mentra to convert between uppercase and lowercase letters:
  "A" → "a"   (uppercase to lowercase)
  "a" → "A"   (lowercase to uppercase)

Single-character outputs in both directions — proven to work with byte-level
generation. Uses 10 diverse training phrasings per direction so the model
learns the case conversion rule, not one sentence structure.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_case_convert'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-case-convert'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Ten diverse training phrasings per direction. These use different syntactic
# structures so the model learns the case rule, not one sentence template.
TRAIN_TEMPLATES_UPPER_TO_LOWER = [
    'Convert uppercase {UPPER} to lowercase.',
    'What is the lowercase form of {UPPER}?',
    'Write {UPPER} in lowercase.',
    'Lowercase version of {UPPER}:',
    '{UPPER} as a lowercase letter:',
    'Small letter matching {UPPER}:',
    '{UPPER} lowercased:',
    'Lowercase equivalent of {UPPER}:',
    'Give me smallcase {UPPER}:',
    'Turn {UPPER} into lowercase:',
]

TRAIN_TEMPLATES_LOWER_TO_UPPER = [
    'Convert lowercase {lower} to uppercase.',
    'What is the uppercase form of {lower}?',
    'Write {lower} in uppercase.',
    'Uppercase version of {lower}:',
    '{lower} as an uppercase letter:',
    'Big letter matching {lower}:',
    '{lower} uppercased:',
    'Uppercase equivalent of {lower}:',
    'Give me bigcase {lower}:',
    'Turn {lower} into uppercase:',
]

# Held-out phrasings for transfer (unseen sentence structure)
HELDOUT_TEMPLATES_UPPER_TO_LOWER = [
    'Give me the lowercase letter for {UPPER}.',
]

HELDOUT_TEMPLATES_LOWER_TO_UPPER = [
    'Give me the uppercase letter for {lower}.',
]


def _make_pair(letter: str) -> tuple[str, str]:
    """Return (uppercase_char, lowercase_char) for a letter."""
    return letter.upper(), letter.lower()


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_case_convert/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training() -> list[dict]:
    """Build training rows with multiple phrasings per direction.

    For each letter a-z:
      - Uppercase→lowercase × 10 phrasings
      - Lowercase→uppercase × 10 phrasings
    Total: 26 letters × 10 phrasings × 2 directions = 520 rows.
    """
    rows = []
    idx = 0
    for ch in LETTERS:
        UPPER, lower = _make_pair(ch)

        # Uppercase → lowercase × 10 phrasings
        for template in TRAIN_TEMPLATES_UPPER_TO_LOWER:
            instruction = template.format(UPPER=UPPER)
            text = f'{instruction}\n{lower}'
            rows.append(make_doc(
                f'char-convert-train-upper-to-lower-{ch}-{idx:03d}',
                text, 'train', 'character-generation', f'char:convert:{ch}',
            ))
            idx += 1

        # Lowercase → uppercase × 10 phrasings
        for template in TRAIN_TEMPLATES_LOWER_TO_UPPER:
            instruction = template.format(lower=lower)
            text = f'{instruction}\n{UPPER}'
            rows.append(make_doc(
                f'char-convert-train-lower-to-upper-{ch}-{idx:03d}',
                text, 'train', 'character-generation', f'char:convert:{ch}',
            ))
            idx += 1

    return rows


def build_development() -> list[dict]:
    """Build development rows: same pairs, unseen phrasing.

    For each letter a-z:
      - Uppercase→lowercase × 1 phrasing
      - Lowercase→uppercase × 1 phrasing
    Total: 26 letters × 1 phrasing × 2 directions = 52 rows.
    """
    rows = []
    idx = 0
    for ch in LETTERS:
        UPPER, lower = _make_pair(ch)

        # Uppercase → lowercase
        instruction = HELDOUT_TEMPLATES_UPPER_TO_LOWER[0].format(UPPER=UPPER)
        text = f'{instruction}\n{lower}'
        rows.append(make_doc(
            f'char-convert-dev-upper-to-lower-{ch}-{idx:03d}',
            text, 'development', 'character-generation', f'char:convert:{ch}',
        ))
        idx += 1

        # Lowercase → uppercase
        instruction = HELDOUT_TEMPLATES_LOWER_TO_UPPER[0].format(lower=lower)
        text = f'{instruction}\n{UPPER}'
        rows.append(make_doc(
            f'char-convert-dev-lower-to-upper-{ch}-{idx:03d}',
            text, 'development', 'character-generation', f'char:convert:{ch}',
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
