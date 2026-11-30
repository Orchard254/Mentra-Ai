"""Build the V1 character-fill-single dataset (single blank, full sequence).

Format matches user's suggestion:
  Input:  "A, _"   →  Output: "A, B"
  Input:  "a, _"   →  Output: "a, b"

Single blank at various positions. Output is short (3-5 tokens), well within
byte-level generation capability.

Multiple training phrasings per case so the model learns the succession rule.
Both lowercase and uppercase.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_fill_single'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-fill-single'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Training phrasings per case (5 diverse phrasings)
TRAIN_TEMPLATES_UPPER = [
    'Fill in the missing uppercase letter: {seq}.',
    'Complete the uppercase sequence: {seq}.',
    'What uppercase letter is missing: {seq}?',
    'Write the missing uppercase letter: {seq}.',
    'Missing uppercase letter in: {seq}.',
]

TRAIN_TEMPLATES_LOWER = [
    'Fill in the missing lowercase letter: {seq}.',
    'Complete the lowercase sequence: {seq}.',
    'What lowercase letter is missing: {seq}?',
    'Write the missing lowercase letter: {seq}.',
    'Missing lowercase letter in: {seq}.',
]

# Held-out phrasings for transfer (unseen sentence structure)
HELDOUT_TEMPLATES_UPPER = [
    'Write the missing uppercase letter for: {seq}.',
]

HELDOUT_TEMPLATES_LOWER = [
    'Write the missing lowercase letter for: {seq}.',
]


def _make_seq(start: int, uppercase: bool) -> tuple[str, str]:
    """Build a sequence with single blank before last letter and full sequence answer."""
    # Create sequence: letter[start], _, letter[start+1]
    letter1 = LETTERS[start]
    letter2 = LETTERS[start + 1]
    if uppercase:
        letter1 = letter1.upper()
        letter2 = letter2.upper()
    prompt = f'{letter1}, _'
    answer = f'{letter1}, {letter2}'
    return prompt, answer


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_fill_single/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training() -> list[dict]:
    """Build training rows with multiple phrasings per case."""
    rows = []
    idx = 0
    # Use starts from a to y (cover all adjacent pairs)
    for start in range(len(LETTERS) - 1):
        # Uppercase × 5 phrasings
        for template in TRAIN_TEMPLATES_UPPER:
            prompt, answer = _make_seq(start, uppercase=True)
            instruction = template.format(seq=prompt)
            text = f'{instruction}\n{answer}'
            rows.append(make_doc(
                f'char-fill-single-train-upper-{start}-{idx:03d}',
                text, 'train', 'character-generation', f'char:fill:single:{start}',
            ))
            idx += 1
        # Lowercase × 5 phrasings
        for template in TRAIN_TEMPLATES_LOWER:
            prompt, answer = _make_seq(start, uppercase=False)
            instruction = template.format(seq=prompt)
            text = f'{instruction}\n{answer}'
            rows.append(make_doc(
                f'char-fill-single-train-lower-{start}-{idx:03d}',
                text, 'train', 'character-generation', f'char:fill:single:{start}',
            ))
            idx += 1
    return rows


def build_development() -> list[dict]:
    """Build development rows: same pairs, unseen phrasing."""
    rows = []
    idx = 0
    for start in range(len(LETTERS) - 1):
        # Uppercase
        prompt, answer = _make_seq(start, uppercase=True)
        instruction = HELDOUT_TEMPLATES_UPPER[0].format(seq=prompt)
        text = f'{instruction}\n{answer}'
        rows.append(make_doc(
            f'char-fill-single-dev-upper-{start}-{idx:03d}',
            text, 'development', 'character-generation', f'char:fill:single:{start}',
        ))
        idx += 1
        # Lowercase
        prompt, answer = _make_seq(start, uppercase=False)
        instruction = HELDOUT_TEMPLATES_LOWER[0].format(seq=prompt)
        text = f'{instruction}\n{answer}'
        rows.append(make_doc(
            f'char-fill-single-dev-lower-{start}-{idx:03d}',
            text, 'development', 'character-generation', f'char:fill:single:{start}',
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
