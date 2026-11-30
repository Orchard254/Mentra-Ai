"""Build the V1 character-succession dataset (what letter comes between).

Teaches Mentra letter succession: given two letters with one missing in
between, predict the middle letter. Multiple training phrasings so the model
learns the succession rule, not one sentence structure. Answers are single
characters so byte-level generation handles them easily.

Examples:
  "Write uppercase: A _ C." → "B"
  "The letter between A and C is:" → "B"
  "Fill in the blank: A _ C." → "b"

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

# Three training phrasings per case so the model learns the succession rule,
# not one sentence structure.
TRAIN_TEMPLATES_UPPER = [
    'Write uppercase: {PREV} _ {NXT}.',
    'The uppercase letter between {PREV} and {NXT} is:',
    'Fill in the blank uppercase: {PREV} _ {NXT}.',
]

TRAIN_TEMPLATES_LOWER = [
    'Write lowercase: {prev} _ {nxt}.',
    'The lowercase letter between {prev} and {nxt} is:',
    'Fill in the blank lowercase: {prev} _ {nxt}.',
]

# Held-out phrasings for transfer: unseen sentence structure.
HELDOUT_TEMPLATES_UPPER = [
    'What is the uppercase letter between {PREV} and {NXT}?',
]

HELDOUT_TEMPLATES_LOWER = [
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
      - Uppercase × 3 phrasings = 72 rows
      - Lowercase × 3 phrasings = 72 rows
    Total: 24 triples × 3 phrasings × 2 cases = 144 rows.
    """
    rows = []
    idx = 0
    for i in range(len(LETTERS) - 2):
        prev = LETTERS[i]
        mid = LETTERS[i + 1]
        nxt = LETTERS[i + 2]

        PREV = prev.upper()
        MID = mid.upper()
        NXT = nxt.upper()

        # Uppercase × 3 phrasings
        for template in TRAIN_TEMPLATES_UPPER:
            instruction = template.format(PREV=PREV, NXT=NXT)
            text = f'{instruction}\n{MID}'
            rows.append(make_doc(
                f'char-succ-train-upper-{prev}-{idx:03d}',
                text, 'train', 'character-generation', f'char:succ:{prev}{mid}{nxt}',
            ))
            idx += 1

        # Lowercase × 3 phrasings
        for template in TRAIN_TEMPLATES_LOWER:
            instruction = template.format(prev=prev, nxt=nxt)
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
    Total: 24 triples × 1 phrasing × 2 cases = 48 rows.
    """
    rows = []
    idx = 0
    for i in range(len(LETTERS) - 2):
        prev = LETTERS[i]
        mid = LETTERS[i + 1]
        nxt = LETTERS[i + 2]

        PREV = prev.upper()
        MID = mid.upper()
        NXT = nxt.upper()

        # Uppercase
        instruction = HELDOUT_TEMPLATES_UPPER[0].format(PREV=PREV, NXT=NXT)
        text = f'{instruction}\n{MID}'
        rows.append(make_doc(
            f'char-succ-dev-upper-{prev}-{idx:03d}',
            text, 'development', 'character-generation', f'char:succ:{prev}{mid}{nxt}',
        ))
        idx += 1

        # Lowercase
        instruction = HELDOUT_TEMPLATES_LOWER[0].format(prev=prev, nxt=nxt)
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
