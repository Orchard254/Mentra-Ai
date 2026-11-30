"""Build the V1 character-position dataset.

Teaches Mentra the alphabet fact: what letter is at each position (1-26).
Each position→letter pair is a distinct short mapping, like character-word
(a→apple). Answers are single characters so byte-level generation can handle
them without sequence-length issues.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_position'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-position'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Ordinal words for positions 1-26.
ORDINALS = [
    'first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh',
    'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth', 'thirteenth',
    'fourteenth', 'fifteenth', 'sixteenth', 'seventeenth', 'eighteenth',
    'nineteenth', 'twentieth', 'twenty-first', 'twenty-second',
    'twenty-third', 'twenty-fourth', 'twenty-fifth', 'twenty-sixth',
]

# Training phrasings: "What is the {ordinal} letter?" → lowercase letter.
TRAIN_TEMPLATES = [
    'What is the {ordinal} letter?',
]

# Held-out phrasings for transfer: same positions, unseen phrasing.
HELDOUT_TEMPLATES = [
    'Tell me the {ordinal} letter.',
]


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_position/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training() -> list[dict]:
    """Build training rows: 26 positions × lowercase only = 26 rows.

    Each row: "What is the {ordinal} letter?" → single lowercase letter.
    Distinct mapping per position (like character-word's letter→word).
    """
    rows = []
    for pos in range(1, 27):
        ordinal = ORDINALS[pos - 1]
        letter = LETTERS[pos - 1]
        instruction = TRAIN_TEMPLATES[0].format(ordinal=ordinal)
        text = f'{instruction}\n{letter}'
        rows.append(make_doc(
            f'char-pos-train-{pos:02d}',
            text, 'train', 'character-generation', f'char:pos:{pos}',
        ))
    return rows


def build_development() -> list[dict]:
    """Build development rows: 26 positions, unseen phrasing = 26 rows.

    Tests phrasing transfer: can Mentra answer "Tell me the {ordinal} letter."
    after training on "What is the {ordinal} letter?"?
    """
    rows = []
    for pos in range(1, 27):
        ordinal = ORDINALS[pos - 1]
        letter = LETTERS[pos - 1]
        instruction = HELDOUT_TEMPLATES[0].format(ordinal=ordinal)
        text = f'{instruction}\n{letter}'
        rows.append(make_doc(
            f'char-pos-dev-{pos:02d}',
            text, 'development', 'character-generation', f'char:pos:{pos}',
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
