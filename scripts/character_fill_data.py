"""Build the V1 character-fill dataset (single underscore blank, full sequence output).

Format matches user's suggestion:
  Input:  "A, _, B"  →  Output: "A, B, C"

Multiple training phrasings per case so the model learns the succession rule.
Both lowercase and uppercase.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_fill'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-fill'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Sequence patterns: (start_index, length, blank_positions)
# Each pattern generates a sequence of consecutive letters with blanks at
# the given positions. Output is the FULL sequence with blanks filled.
PATTERNS = [
    (5, [1, 3]),   # A, _, C, _, E  ->  A, B, C, D, E
    (4, [1, 2]),   # A, _, _, D    ->  A, B, C, D
    (5, [2]),      # F, G, _, I, J -> F, G, H, I, J
]


def _make_seq(start: int, length: int, blanks: list[int], uppercase: bool) -> tuple[str, str]:
    """Build a sequence with single-underscore blanks and full sequence answer."""
    prompt_tokens = []
    answer_tokens = []
    for pos in range(length):
        letter_idx = start + pos
        if letter_idx >= len(LETTERS):
            break
        letter = LETTERS[letter_idx]
        if uppercase:
            letter = letter.upper()
        if pos in blanks:
            prompt_tokens.append('_')
            answer_tokens.append(letter)
        else:
            prompt_tokens.append(letter)
            answer_tokens.append(letter)
    prompt = ', '.join(prompt_tokens)
    answer = ', '.join(answer_tokens)
    return prompt, answer


# Training phrasings per case (5 diverse phrasings)
TRAIN_TEMPLATES_UPPER = [
    'Fill in the missing uppercase letters: {seq}.',
    'Complete the uppercase sequence: {seq}.',
    'What uppercase letters are missing: {seq}?',
    'Write the missing uppercase letters: {seq}.',
    'Missing uppercase letters in: {seq}.',
]

TRAIN_TEMPLATES_LOWER = [
    'Fill in the missing lowercase letters: {seq}.',
    'Complete the lowercase sequence: {seq}.',
    'What lowercase letters are missing: {seq}?',
    'Write the missing lowercase letters: {seq}.',
    'Missing lowercase letters in: {seq}.',
]

# Held-out phrasings for transfer (unseen sentence structure)
HELDOUT_TEMPLATES_UPPER = [
    'Write the missing uppercase letters for: {seq}.',
]

HELDOUT_TEMPLATES_LOWER = [
    'Write the missing lowercase letters for: {seq}.',
]


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_fill/{split}.jsonl'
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
    starts = [0, 3, 6, 9, 12, 15, 18]
    for start in starts:
        for length, blanks in PATTERNS:
            if start + length > len(LETTERS):
                continue
            # Uppercase × 5 phrasings
            for template in TRAIN_TEMPLATES_UPPER:
                prompt, answer = _make_seq(start, length, blanks, uppercase=True)
                instruction = template.format(seq=prompt)
                text = f'{instruction}\n{answer}'
                rows.append(make_doc(
                    f'char-fill-train-upper-{start}-{length}-{idx:03d}',
                    text, 'train', 'character-generation', f'char:fill:{start}:{length}',
                ))
                idx += 1
            # Lowercase × 5 phrasings
            for template in TRAIN_TEMPLATES_LOWER:
                prompt, answer = _make_seq(start, length, blanks, uppercase=False)
                instruction = template.format(seq=prompt)
                text = f'{instruction}\n{answer}'
                rows.append(make_doc(
                    f'char-fill-train-lower-{start}-{length}-{idx:03d}',
                    text, 'train', 'character-generation', f'char:fill:{start}:{length}',
                ))
                idx += 1
    return rows


def build_development() -> list[dict]:
    """Build development rows: same sequences, unseen phrasing."""
    rows = []
    idx = 0
    starts = [1, 4, 7, 10, 13, 16, 19]
    for start in starts:
        for length, blanks in PATTERNS:
            if start + length > len(LETTERS):
                continue
            # Uppercase
            prompt, answer = _make_seq(start, length, blanks, uppercase=True)
            instruction = HELDOUT_TEMPLATES_UPPER[0].format(seq=prompt)
            text = f'{instruction}\n{answer}'
            rows.append(make_doc(
                f'char-fill-dev-upper-{start}-{length}-{idx:03d}',
                text, 'development', 'character-generation', f'char:fill:{start}:{length}',
            ))
            idx += 1
            # Lowercase
            prompt, answer = _make_seq(start, length, blanks, uppercase=False)
            instruction = HELDOUT_TEMPLATES_LOWER[0].format(seq=prompt)
            text = f'{instruction}\n{answer}'
            rows.append(make_doc(
                f'char-fill-dev-lower-{start}-{length}-{idx:03d}',
                text, 'development', 'character-generation', f'char:fill:{start}:{length}',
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
