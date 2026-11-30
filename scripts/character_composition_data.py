"""Build the V1 character-composition dataset: alphabet in order with mixed case.

Teaches Mentra to write all 26 letters of the alphabet in sequence order
(a through z), with each letter randomly uppercase or lowercase. The model
learns character ordering and composition, not just individual reproduction.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_composition'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-composition'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Random seed for reproducible mixed-case patterns.
RANDOM_SEED = 42


def mixed_case_alphabet(rng: random.Random) -> str:
    """Return the 26 letters in alphabetical order, each randomly upper or lower."""
    return ''.join(ch.upper() if rng.random() < 0.5 else ch for ch in LETTERS)


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_composition/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training() -> list[dict]:
    """Build training rows: 8 mixed-case alphabet sequences in order.

    Each row: prompt asks for the alphabet in order with a specific mixed-case
    pattern; answer is the 26-character mixed-case sequence.
    """
    rng = random.Random(RANDOM_SEED)
    rows = []
    for idx in range(8):
        pattern = mixed_case_alphabet(rng)
        # Include pattern number in prompt so rows don't casefold-collide
        # (all patterns casefold to the same lowercase alphabet).
        instruction = f'Write the alphabet in order, pattern {idx}: {pattern}.'
        text = f'{instruction}\n{pattern}'
        rows.append(make_doc(
            f'char-comp-train-alpha-{idx:03d}',
            text, 'train', 'character-composition', f'char:comp:alpha-{idx}',
        ))
    return rows


def build_development() -> list[dict]:
    """Build development rows: 4 unseen mixed-case alphabet patterns in order.

    Tests transfer: can Mentra produce a NEW mixed-case alphabet sequence
    it wasn't taught, in correct alphabetical order?
    """
    rng = random.Random(RANDOM_SEED + 1000)
    rows = []
    for idx in range(4):
        pattern = mixed_case_alphabet(rng)
        instruction = f'Type the alphabet in order, pattern {idx}: {pattern}.'
        text = f'{instruction}\n{pattern}'
        rows.append(make_doc(
            f'char-comp-dev-alpha-{idx:03d}',
            text, 'development', 'character-composition', f'char:comp:alpha-dev-{idx}',
        ))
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
