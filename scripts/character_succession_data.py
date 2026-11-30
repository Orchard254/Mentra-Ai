"""Build the V1 character-succession dataset (what letter comes between).

Teaches Mentra letter succession: given two letters with one missing in
between, predict the middle letter. Answers are single characters so
byte-level generation handles them easily.

Examples:
  "Write uppercase: A _ C." → "B"
  "Write lowercase: a _ c." → "b"

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_succession'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-succession'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Train phrasings. 'uppercase'/'lowercase' prefix prevents casefold collision
# between upper and lower versions of the same triple.
TRAIN_TEMPLATES = [
    'Write uppercase: {PREV} _ {NXT}.',
    'Write lowercase: {prev} _ {nxt}.',
]

# Held-out phrasings for transfer: same pairs, unseen phrasing.
HELDOUT_TEMPLATES = [
    'What is the uppercase letter between {PREV} and {NXT}?',
    'What is the lowercase letter between {prev} and {nxt}?',
]


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_succession/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training() -> list[dict]:
    """Build training rows.

    For each adjacent triple (a,b,c), (b,c,d), ... (x,y,z):
      - Uppercase: "Write uppercase: A _ C." → "B"
      - Lowercase: "Write lowercase: a _ c." → "b"
    Total: 24 triples × 2 cases = 48 rows.
    """
    rows = []
    idx = 0
    for i in range(len(LETTERS) - 2):
        prev = LETTERS[i]
        mid = LETTERS[i + 1]
        nxt = LETTERS[i + 2]

        # Uppercase
        PREV = prev.upper()
        MID = mid.upper()
        NXT = nxt.upper()
        instruction = TRAIN_TEMPLATES[0].format(PREV=PREV, NXT=NXT)
        text = f'{instruction}\n{MID}'
        rows.append(make_doc(
            f'char-succ-train-upper-{prev}-{idx:03d}',
            text, 'train', 'character-generation', f'char:succ:{prev}{mid}{nxt}',
        ))
        idx += 1

        # Lowercase
        instruction = TRAIN_TEMPLATES[1].format(prev=prev, nxt=nxt)
        text = f'{instruction}\n{mid}'
        rows.append(make_doc(
            f'char-succ-train-lower-{prev}-{idx:03d}',
            text, 'train', 'character-generation', f'char:succ:{prev}{mid}{nxt}',
        ))
        idx += 1

    return rows


def build_development() -> list[dict]:
    """Build development rows: same triples, unseen phrasing.

    For each adjacent triple:
      - Uppercase: "What is the uppercase letter between A and C?" → "B"
      - Lowercase: "What is the lowercase letter between a and c?" → "b"
    Total: 24 triples × 2 cases = 48 rows.
    """
    rows = []
    idx = 0
    for i in range(len(LETTERS) - 2):
        prev = LETTERS[i]
        mid = LETTERS[i + 1]
        nxt = LETTERS[i + 2]

        # Uppercase
        PREV = prev.upper()
        MID = mid.upper()
        NXT = nxt.upper()
        instruction = HELDOUT_TEMPLATES[0].format(PREV=PREV, NXT=NXT)
        text = f'{instruction}\n{MID}'
        rows.append(make_doc(
            f'char-succ-dev-upper-{prev}-{idx:03d}',
            text, 'development', 'character-generation', f'char:succ:{prev}{mid}{nxt}',
        ))
        idx += 1

        # Lowercase
        instruction = HELDOUT_TEMPLATES[1].format(prev=prev, nxt=nxt)
        text = f'{instruction}\n{mid}'
        rows.append(make_doc(
            f'char-succ-dev-lower-{prev}-{idx:03d}',
            text, 'development', 'character-generation', f'char:succ:{prev}{mid}{nxt}',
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
