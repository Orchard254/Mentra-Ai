"""Build the V1 character-retention dataset (restore individual letter generation).

Teaches Mentra to generate individual lowercase letters a-z, reinforcing
character retention after case-conversion training. Uses simple phrasings
consistent with character-alpha training.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_retention'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-retention'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Simple training phrasings (same as character-alpha training phrasings)
TRAIN_TEMPLATES = [
    'Write the character {ch}.',
    'Produce the letter {ch}.',
    'Generate lowercase letter {ch}.',
    'What character is requested: {ch}? Write it.',
]

# Held-out phrasings for transfer testing (same as character-alpha dev phrasings)
HELDOUT_TEMPLATES = [
    'Type the letter {ch}.',
    'Output the character {ch}.',
    'Spell the letter {ch}.',
    'What is the character {ch}?',
]


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_retention/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training() -> list[dict]:
    """Build training rows: 26 letters × 4 phrasings = 104 rows."""
    rows = []
    idx = 0
    for ch in LETTERS:
        for template in TRAIN_TEMPLATES:
            instruction = template.format(ch=ch)
            text = f'{instruction}\n{ch}'
            rows.append(make_doc(
                f'char-retention-train-{ch}-{idx:03d}',
                text, 'train', 'character-generation', f'char:retention:{ch}',
            ))
            idx += 1
    return rows


def build_development() -> list[dict]:
    """Build development rows: 26 letters × 4 unseen phrasings = 104 rows."""
    rows = []
    idx = 0
    for ch in LETTERS:
        for template in HELDOUT_TEMPLATES:
            instruction = template.format(ch=ch)
            text = f'{instruction}\n{ch}'
            rows.append(make_doc(
                f'char-retention-dev-{ch}-{idx:03d}',
                text, 'development', 'character-generation', f'char:retention:{ch}',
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
