"""Build the V1 character-to-word association dataset.

Teaches Mentra to generate a word starting with a given letter.
Design: research/V1_CHARACTER_WORD_PLAN.md (to be created)

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_word'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-word'
STAGE = 'letters'

# Letter → word mapping (26 letters)
LETTER_WORDS = {
    'a': 'apple', 'b': 'boy', 'c': 'cat', 'd': 'dog', 'e': 'elephant',
    'f': 'fish', 'g': 'goat', 'h': 'hat', 'i': 'ice', 'j': 'jar',
    'k': 'kite', 'l': 'lion', 'm': 'moon', 'n': 'nose', 'o': 'orange',
    'p': 'pen', 'q': 'queen', 'r': 'rat', 's': 'sun', 't': 'tree',
    'u': 'umbrella', 'v': 'van', 'w': 'web', 'x': 'ox', 'y': 'yak',
    'z': 'zebra',
}

# Varied instruction templates for character-to-word generation
TEMPLATES = [
    'Give me a word starting with {ch}.',
    'Word beginning with {ch}:',
    '{ch} starts with:',
    'Name a word starting with {ch}:',
    'A word that starts with {ch} is:',
    'Tell me a word beginning with {ch}:',
    'What word starts with {ch}?:',
    'First word with {ch}:',
]

# Unseen phrasings for transfer testing (not in training)
HELDOUT_TEMPLATES = [
    'A word beginning with {ch}:',
    '{ch} begins with:',
    'Give me one word starting with {ch}.',
    'Name one word beginning with {ch}:',
    'A word starting with {ch}:',
    'Tell me one word beginning with {ch}:',
    'What word starts with {ch}?:',
    'First word beginning with {ch}:',
]


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_word/{split}.jsonl'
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
    for ch in sorted(LETTER_WORDS.keys()):
        word = LETTER_WORDS[ch]
        for template in TEMPLATES[:4]:  # Use first 4 templates for training
            instruction = template.format(ch=ch)
            text = f'{instruction}\n{word}'
            rows.append(make_doc(
                f'char-word-train-{ch}-{idx:03d}',
                text, 'train', 'character-generation', f'char:word:{ch}',
            ))
            idx += 1
    return rows


def build_development() -> list[dict]:
    """Build development rows: held-out phrasings for transfer testing."""
    rows = []
    idx = 0
    for ch in sorted(LETTER_WORDS.keys()):
        word = LETTER_WORDS[ch]
        for template in HELDOUT_TEMPLATES[:4]:  # Use first 4 unseen phrasings
            instruction = template.format(ch=ch)
            text = f'{instruction}\n{word}'
            rows.append(make_doc(
                f'char-word-dev-{ch}-{idx:03d}',
                text, 'development', 'character-generation', f'char:word:{ch}',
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
