"""Build the V1 character-case dataset (simple version).

Teaches Mentra uppercase vs lowercase by generating both cases for half the
alphabet (a-m). Transfer tests use the SAME letters with unseen phrasings.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_case'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-case'
STAGE = 'letters'

# Half the alphabet: a-m (13 letters)
LETTERS = 'abcdefghijklm'

# Training phrasings: Write uppercase/lowercase {letter}
TRAIN_TEMPLATES = [
    'Write uppercase {CH}.',
    'Write lowercase {ch}.',
]

# Held-out phrasings for transfer: Type uppercase/lowercase {letter} (same letters)
HELDOUT_TEMPLATES = [
    'Type uppercase {CH}.',
    'Type lowercase {ch}.',
]


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_case/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training() -> list[dict]:
    """Build training rows: 13 letters × 2 cases × 2 templates = 52 rows."""
    rows = []
    idx = 0
    for ch in LETTERS:
        CH = ch.upper()
        for template in TRAIN_TEMPLATES:
            instruction = template.format(ch=ch, CH=CH)
            answer = CH if '{CH}' in template else ch
            text = f'{instruction}\n{answer}'
            rows.append(make_doc(
                f'char-case-train-{ch}-{idx:03d}',
                text, 'train', 'character-generation', f'char:case:{ch}',
            ))
            idx += 1
    return rows


def build_development() -> list[dict]:
    """Build development rows: SAME letters a-m, unseen phrasings.

    13 letters × 2 cases × 2 templates = 52 rows.
    Tests phrasing transfer on letters already taught.
    """
    rows = []
    idx = 0
    for ch in LETTERS:
        CH = ch.upper()
        for template in HELDOUT_TEMPLATES:
            instruction = template.format(ch=ch, CH=CH)
            answer = CH if '{CH}' in template else ch
            text = f'{instruction}\n{answer}'
            rows.append(make_doc(
                f'char-case-dev-{ch}-{idx:03d}',
                text, 'development', 'character-generation', f'char:case:{ch}',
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
