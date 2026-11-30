"""Build the V1 character-case-pair dataset (Aa, Bb, Cc — same letter, different cases).

Teaches Mentra that uppercase and lowercase are the same letter by showing
them as paired units:
  "A" → "Aa"    (uppercase to pair)
  "a" → "Aa"    (lowercase to pair)

Multiple training phrasings per direction, each explicitly marked as
uppercase or lowercase to avoid casefold collisions.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_case_pair'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-case-pair'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Ten direction-explicit training phrasings per direction.
# Every template includes "uppercase" or "lowercase" explicitly so that
# casefold() (which maps both 'A' and 'a' to 'a') does not cause collisions
# between the two directions.
TRAIN_TEMPLATES_UPPER_TO_PAIR = [
    'Show the pair for uppercase {UPPER}.',
    'Write the uppercase/lowercase pair starting with uppercase {UPPER}.',
    'What is the letter pair starting with uppercase {UPPER}?',
    'Give me both cases starting with uppercase {UPPER}.',
    'Uppercase {UPPER} in both cases:',
    'Pair uppercase {UPPER} with its lowercase form:',
    'Uppercase {UPPER} paired with its lowercase match:',
    'Both forms starting with uppercase {UPPER}:',
    'Write uppercase {UPPER} and its smallcase partner:',
    'Complete the pair starting with uppercase {UPPER}:',
]

TRAIN_TEMPLATES_LOWER_TO_PAIR = [
    'Show the pair for lowercase {lower}.',
    'Write the uppercase/lowercase pair starting with lowercase {lower}.',
    'What is the letter pair starting with lowercase {lower}?',
    'Give me both cases starting with lowercase {lower}.',
    'Lowercase {lower} in both cases:',
    'Pair lowercase {lower} with its uppercase form:',
    'Lowercase {lower} paired with its uppercase match:',
    'Both forms starting with lowercase {lower}:',
    'Write lowercase {lower} and its bigcase partner:',
    'Complete the pair starting with lowercase {lower}:',
]

# Held-out phrasings for transfer (explicitly direction-marked)
HELDOUT_TEMPLATES_UPPER_TO_PAIR = [
    'Both cases starting with uppercase {UPPER}:',
]

HELDOUT_TEMPLATES_LOWER_TO_PAIR = [
    'Both cases starting with lowercase {lower}:',
]


def _make_pair(letter: str) -> tuple[str, str]:
    """Return (uppercase_char, lowercase_char) for a letter."""
    return letter.upper(), letter.lower()


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_case_pair/{split}.jsonl'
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
      - Uppercase→pair × 10 phrasings
      - Lowercase→pair × 10 phrasings
    Total: 26 letters × 10 phrasings × 2 directions = 520 rows.
    """
    rows = []
    idx = 0
    for ch in LETTERS:
        UPPER, lower = _make_pair(ch)
        pair = UPPER + lower  # "Aa", "Bb", etc.

        # Uppercase → pair × 10 phrasings
        for template in TRAIN_TEMPLATES_UPPER_TO_PAIR:
            instruction = template.format(UPPER=UPPER)
            text = f'{instruction}\n{pair}'
            rows.append(make_doc(
                f'char-pair-train-upper-to-pair-{ch}-{idx:03d}',
                text, 'train', 'character-generation', f'char:pair:{ch}',
            ))
            idx += 1

        # Lowercase → pair × 10 phrasings
        for template in TRAIN_TEMPLATES_LOWER_TO_PAIR:
            instruction = template.format(lower=lower)
            text = f'{instruction}\n{pair}'
            rows.append(make_doc(
                f'char-pair-train-lower-to-pair-{ch}-{idx:03d}',
                text, 'train', 'character-generation', f'char:pair:{ch}',
            ))
            idx += 1

    return rows


def build_development() -> list[dict]:
    """Build development rows: same pairs, unseen phrasing.

    For each letter a-z:
      - Uppercase→pair × 1 phrasing
      - Lowercase→pair × 1 phrasing
    Total: 26 letters × 1 phrasing × 2 directions = 52 rows.
    """
    rows = []
    idx = 0
    for ch in LETTERS:
        UPPER, lower = _make_pair(ch)
        pair = UPPER + lower

        # Uppercase → pair
        instruction = HELDOUT_TEMPLATES_UPPER_TO_PAIR[0].format(UPPER=UPPER)
        text = f'{instruction}\n{pair}'
        rows.append(make_doc(
            f'char-pair-dev-upper-to-pair-{ch}-{idx:03d}',
            text, 'development', 'character-generation', f'char:pair:{ch}',
        ))
        idx += 1

        # Lowercase → pair
        instruction = HELDOUT_TEMPLATES_LOWER_TO_PAIR[0].format(lower=lower)
        text = f'{instruction}\n{pair}'
        rows.append(make_doc(
            f'char-pair-dev-lower-to-pair-{ch}-{idx:03d}',
            text, 'development', 'character-generation', f'char:pair:{ch}',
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
