"""Build the V1 character-compose dataset (construct sequences from supplied letters).

Teaches Mentra to construct a character sequence from individual supplied letters.
Examples:
  "Compose: c a t" -> "cat"
  "Make a sequence from: a b c" -> "abc"
  "Combine these letters: x y z" -> "xyz"
  "Write these letters together: m n o p" -> "mnop"

Training uses consecutive letter groups (possibly shuffled). Development uses
genuinely different structures: non-consecutive letters, reverse order, and
repetitions — testing structural generalisation, not just phrasing transfer.

Uses concatenated output without commas.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_compose'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-compose'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Number of letters per sequence: 3 to 5
SEQ_LENGTHS = [3, 4, 5]

# Training phrasings per case (6 diverse phrasings each)
TRAIN_TEMPLATES_UPPER = [
    'Compose these UPPERCASE letters: {SEQ}',
    'Make a UPPERCASE sequence from: {SEQ}',
    'Combine these UPPERCASE letters: {SEQ}',
    'Write these UPPERCASE letters together: {SEQ}',
    'Form a UPPERCASE sequence: {SEQ}',
    'Assemble: {SEQ}',
]

TRAIN_TEMPLATES_LOWER = [
    'Compose these lowercase letters: {SEQ}',
    'Make a sequence from: {SEQ}',
    'Combine these lowercase letters: {SEQ}',
    'Write these letters together: {SEQ}',
    'Form a sequence: {SEQ}',
    'Assemble: {SEQ}',
]

# Held-out phrasings for transfer (unseen sentence structure, case-distinguishing)
HELDOUT_TEMPLATES_UPPER = [
    'What UPPERCASE sequence do these letters make: {SEQ}',
]

HELDOUT_TEMPLATES_LOWER = [
    'What sequence do these letters make: {SEQ}',
]


def _letters_spaced(letters: list[str]) -> str:
    """Join letters with spaces for the prompt."""
    return ' '.join(letters)


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_compose/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def _norm(text: str) -> str:
    """Casefold + whitespace-collapse for duplicate detection."""
    import unicodedata
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def build_training() -> list[dict]:
    """Build training rows covering letter composition.

    Uses consecutive letter groups from the alphabet, presented in shuffled
    order. For each starting position and length, generates phrasings per case.
    Covers all 26 letters across multiple positions and sequence lengths.

    Duplicates skipped so every row has unique normalized text.
    """
    rows = []
    idx = 0
    seen_texts: set[str] = set()

    rng = random.Random(20261130)

    for length in SEQ_LENGTHS:
        for start in range(0, len(LETTERS) - length + 1):
            # Consecutive letter group
            group = [LETTERS[start + i] for i in range(length)]
            # Shuffled version for variety
            shuffled = list(group)
            rng.shuffle(shuffled)

            for letters in (group, shuffled):
                seq_spaced = _letters_spaced(letters)
                answer = ''.join(letters)

                # Uppercase version
                seq_upper = seq_spaced.upper()
                ans_upper = answer.upper()
                for template in TRAIN_TEMPLATES_UPPER:
                    instruction = template.format(SEQ=seq_upper)
                    text = f'{instruction}\n{ans_upper}'
                    if _norm(text) in seen_texts:
                        continue
                    seen_texts.add(_norm(text))
                    rows.append(make_doc(
                        f'char-compose-train-upper-{start}-{length}-{idx:03d}',
                        text, 'train', 'character-generation',
                        f'char:compose:{length}:{start}',
                    ))
                    idx += 1

                # Lowercase version
                seq_lower = seq_spaced
                ans_lower = answer
                for template in TRAIN_TEMPLATES_LOWER:
                    instruction = template.format(SEQ=seq_lower)
                    text = f'{instruction}\n{ans_lower}'
                    if _norm(text) in seen_texts:
                        continue
                    seen_texts.add(_norm(text))
                    rows.append(make_doc(
                        f'char-compose-train-lower-{start}-{length}-{idx:03d}',
                        text, 'train', 'character-generation',
                        f'char:compose:{length}:{start}',
                    ))
                    idx += 1

    return rows


def build_development() -> list[dict]:
    """Build development rows using structurally different combinations.

    Three categories NOT seen in training:
    1. Non-consecutive letters (skip pattern): a c e g → "aceg"
    2. Reverse order: c b a → "cba"
    3. Repetitions: a a b b → "aabb"

    Held-out phrasings used for all dev rows.
    """
    rows = []
    idx = 0
    seen_texts: set[str] = set()

    # Category 1: Non-consecutive step-2 sequences
    for length in SEQ_LENGTHS:
        max_start = len(LETTERS) - (length - 1) * 2 - 1
        for start in range(0, max_start + 1):
            letters = [LETTERS[start + i * 2] for i in range(length)]
            seq_spaced = _letters_spaced(letters)
            answer = ''.join(letters)

            # Uppercase
            instruction = HELDOUT_TEMPLATES_UPPER[0].format(SEQ=seq_spaced.upper())
            text = f'{instruction}\n{answer.upper()}'
            if _norm(text) in seen_texts:
                continue
            seen_texts.add(_norm(text))
            rows.append(make_doc(
                f'char-compose-dev-upper-step2-{start}-{length}-{idx:03d}',
                text, 'development', 'character-generation',
                f'char:compose-step2:{length}:{start}',
            ))
            idx += 1

            # Lowercase
            instruction = HELDOUT_TEMPLATES_LOWER[0].format(SEQ=seq_spaced)
            text = f'{instruction}\n{answer}'
            if _norm(text) in seen_texts:
                continue
            seen_texts.add(_norm(text))
            rows.append(make_doc(
                f'char-compose-dev-lower-step2-{start}-{length}-{idx:03d}',
                text, 'development', 'character-generation',
                f'char:compose-step2:{length}:{start}',
            ))
            idx += 1

    # Category 2: Reverse-order consecutive sequences
    for length in SEQ_LENGTHS:
        for start in range(0, len(LETTERS) - length + 1):
            group = [LETTERS[start + i] for i in range(length)]
            letters = list(reversed(group))
            seq_spaced = _letters_spaced(letters)
            answer = ''.join(letters)

            # Uppercase
            instruction = HELDOUT_TEMPLATES_UPPER[0].format(SEQ=seq_spaced.upper())
            text = f'{instruction}\n{answer.upper()}'
            if _norm(text) in seen_texts:
                continue
            seen_texts.add(_norm(text))
            rows.append(make_doc(
                f'char-compose-dev-upper-reverse-{start}-{length}-{idx:03d}',
                text, 'development', 'character-generation',
                f'char:compose-reverse:{length}:{start}',
            ))
            idx += 1

            # Lowercase
            instruction = HELDOUT_TEMPLATES_LOWER[0].format(SEQ=seq_spaced)
            text = f'{instruction}\n{answer}'
            if _norm(text) in seen_texts:
                continue
            seen_texts.add(_norm(text))
            rows.append(make_doc(
                f'char-compose-dev-lower-reverse-{start}-{length}-{idx:03d}',
                text, 'development', 'character-generation',
                f'char:compose-reverse:{length}:{start}',
            ))
            idx += 1

    # Category 3: Repetitions (letters repeated within sequence)
    REPEAT_PATTERNS = [
        ('a', 'a', 'b'),        # aab
        ('a', 'b', 'b'),        # abb
        ('a', 'a', 'a', 'b'),   # aaab
        ('a', 'b', 'b', 'b'),   # abbb
        ('a', 'a', 'b', 'b'),   # aabb
        ('a', 'b', 'a', 'b'),   # abab
        ('x', 'x', 'y'),        # xxy
        ('m', 'm', 'm'),        # mmm
    ]
    for letters in REPEAT_PATTERNS:
        seq_spaced = _letters_spaced(list(letters))
        answer = ''.join(letters)

        # Uppercase
        instruction = HELDOUT_TEMPLATES_UPPER[0].format(SEQ=seq_spaced.upper())
        text = f'{instruction}\n{answer.upper()}'
        if _norm(text) in seen_texts:
            continue
        seen_texts.add(_norm(text))
        rows.append(make_doc(
            f'char-compose-dev-upper-repeat-{"".join(letters)}-{idx:03d}',
            text, 'development', 'character-generation',
            f'char:compose-repeat:{"".join(letters)}',
        ))
        idx += 1

        # Lowercase
        instruction = HELDOUT_TEMPLATES_LOWER[0].format(SEQ=seq_spaced)
        text = f'{instruction}\n{answer}'
        if _norm(text) in seen_texts:
            continue
        seen_texts.add(_norm(text))
        rows.append(make_doc(
            f'char-compose-dev-lower-repeat-{"".join(letters)}-{idx:03d}',
            text, 'development', 'character-generation',
            f'char:compose-repeat:{"".join(letters)}',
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
