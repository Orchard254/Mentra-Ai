"""Build the V1 character-compose dataset (construct sequences from supplied letters).

Training:
- Consecutive letter groups (lengths 3-5), in-order and shuffled
- Repetition patterns (lengths 3-5), e.g. A A B → AAB

Development (5 isolated groups with non-overlapping examples):
- A: Familiar structure (consecutive groups), unseen phrasing
- B: Unseen structure (step-2 only), familiar phrasing
- C: Unseen structure (step-3 sequences), unseen phrasing
- D: Unseen repetition patterns, familiar phrasing
- E: Unseen longer sequences (lengths 6-8), familiar phrasing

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

# Training sequence lengths: 3 to 5
TRAIN_LENGTHS = [3, 4, 5]

# Length-transfer evaluation lengths: 6 to 8
LTRANSFER_LENGTHS = [6, 7, 8]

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

# Unseen phrasings (for Groups A and C)
UNSEEN_TEMPLATES_UPPER = [
    'What UPPERCASE sequence do these letters make: {SEQ}',
    'Produce this UPPERCASE sequence: {SEQ}',
    'Turn these UPPERCASE letters into a sequence: {SEQ}',
]

UNSEEN_TEMPLATES_LOWER = [
    'What sequence do these letters make: {SEQ}',
    'Produce this sequence: {SEQ}',
    'Turn these letters into a sequence: {SEQ}',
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


def _upper_template_set(templates: list[str]) -> list[str]:
    """Return templates with UPPERCASE distinguishing word."""
    return [t.replace('letters:', 'UPPERCASE letters:') if 'letters:' in t
            else t.replace('sequence from:', 'UPPERCASE sequence from:')
            for t in templates]


def _lower_template_set(templates: list[str]) -> list[str]:
    """Return lowercase templates."""
    return templates


def build_training() -> tuple[list[dict], set[str]]:
    """Build training rows covering consecutive groups and repetition patterns.

    Returns (rows, train_answers) where train_answers is the set of all
    answer strings produced in training, for dev non-overlap checking.
    """
    rows = []
    idx = 0
    seen_texts: set[str] = set()
    train_answers: set[str] = set()

    rng = random.Random(20261130)

    # --- Consecutive groups (in-order and shuffled) ---
    for length in TRAIN_LENGTHS:
        for start in range(0, len(LETTERS) - length + 1):
            group = [LETTERS[start + i] for i in range(length)]
            shuffled = list(group)
            rng.shuffle(shuffled)

            for letters in (group, shuffled):
                seq_spaced = _letters_spaced(letters)
                answer = ''.join(letters)
                train_answers.add(answer)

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
                        f'char:compose-train:{length}:{start}',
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
                        f'char:compose-train:{length}:{start}',
                    ))
                    idx += 1

    # --- Repetition patterns ---
    REPEAT_PATTERNS = [
        ('a', 'a', 'b'),      # aab
        ('a', 'b', 'b'),      # abb
        ('a', 'a', 'a'),      # aaa
        ('b', 'b', 'a'),      # bba
        ('a', 'b', 'a'),      # aba
        ('a', 'a', 'b', 'b'), # aabb
        ('a', 'b', 'b', 'b'), # abbb
        ('a', 'a', 'a', 'b'), # aaab
        ('a', 'b', 'a', 'b'), # abab
        ('x', 'x', 'y'),      # xxy
        ('m', 'm', 'm'),      # mmm
        ('p', 'q', 'q'),      # pqq
        ('r', 'r', 'r', 'r'), # rrrr
        ('t', 't', 'u', 't'), # ttut
    ]

    for letters in REPEAT_PATTERNS:
        seq_spaced = _letters_spaced(list(letters))
        answer = ''.join(letters)
        train_answers.add(answer)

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
                f'char-compose-train-upper-repeat-{"".join(letters)}-{idx:03d}',
                text, 'train', 'character-generation',
                f'char:compose-train-repeat:{"".join(letters)}',
            ))
            idx += 1

        # Lowercase version
        for template in TRAIN_TEMPLATES_LOWER:
            instruction = template.format(SEQ=seq_spaced)
            text = f'{instruction}\n{answer}'
            if _norm(text) in seen_texts:
                continue
            seen_texts.add(_norm(text))
            rows.append(make_doc(
                f'char-compose-train-lower-repeat-{"".join(letters)}-{idx:03d}',
                text, 'train', 'character-generation',
                f'char:compose-train-repeat:{"".join(letters)}',
            ))
            idx += 1

    return rows, train_answers


def _dev_group(rows: list[dict], seen_texts: set[str], idx: int, group_letter: str,
               items: list[tuple[list[str], str]], templates_upper: list[str],
               templates_lower: list[str], train_answers: set[str],
               used_dev_answers: set[str]) -> int:
    """Add dev rows for one evaluation group. Returns updated idx.

    Skips items whose answer is already in training or already used in dev.
    """
    for letters, answer in items:
        # Skip if answer already used in training or another dev group
        if answer in train_answers or answer in used_dev_answers:
            continue
        used_dev_answers.add(answer)

        seq_spaced = _letters_spaced(letters)

        # Group D gets a repeat-focused family tag
        fam = f'char:compose-dev-{group_letter}:repeat' if group_letter == 'D' \
            else f'char:compose-dev-{group_letter}:{group_letter}'

        # Uppercase version
        seq_upper = seq_spaced.upper()
        ans_upper = answer.upper()
        for template in templates_upper:
            instruction = template.format(SEQ=seq_upper)
            text = f'{instruction}\n{ans_upper}'
            if _norm(text) in seen_texts:
                continue
            seen_texts.add(_norm(text))
            rows.append(make_doc(
                f'char-compose-dev-{group_letter}-upper-{"".join(letters)}-{idx:03d}',
                text, 'development', 'character-generation',
                fam,
            ))
            idx += 1

        # Lowercase version
        for template in templates_lower:
            instruction = template.format(SEQ=seq_spaced)
            text = f'{instruction}\n{answer}'
            if _norm(text) in seen_texts:
                continue
            seen_texts.add(_norm(text))
            rows.append(make_doc(
                f'char-compose-dev-{group_letter}-lower-{"".join(letters)}-{idx:03d}',
                text, 'development', 'character-generation',
                fam,
            ))
            idx += 1

    return idx


def build_development(train_answers: set[str]) -> list[dict]:
    """Build development rows in 5 isolated groups with non-overlapping examples.

    Group A: Familiar structure (consecutive groups), unseen phrasing
    Group B: Unseen structure (step-2 only), familiar phrasing
    Group C: Unseen structure (step-3 sequences), unseen phrasing
    Group D: Unseen repetition patterns, familiar phrasing
    Group E: Unseen longer sequences (lengths 6-8), familiar phrasing

    All groups use non-overlapping examples — no shared (sequence, answer)
    pairs across groups or with training.
    """
    rows = []
    idx = 0
    seen_texts: set[str] = set()
    used_dev_answers: set[str] = set()

    # ---- Group A: Familiar structure, unseen phrasing ----
    # Consecutive groups (lengths 3-5), using reversed order as the
    # "familiar structure" with unseen phrasing templates.
    group_a_items = []
    for length in TRAIN_LENGTHS:
        for start in range(0, len(LETTERS) - length + 1):
            group = [LETTERS[start + i] for i in range(length)]
            letters = list(reversed(group))
            answer = ''.join(letters)
            group_a_items.append((letters, answer))

    idx = _dev_group(rows, seen_texts, idx, 'A', group_a_items,
                     UNSEEN_TEMPLATES_UPPER, UNSEEN_TEMPLATES_LOWER,
                     train_answers, used_dev_answers)

    # ---- Group B: Unseen structure, familiar phrasing ----
    # Step-2 sequences only (not reverse consecutive, to avoid overlap
    # with training shuffles). Familiar phrasing templates.
    group_b_items = []
    for length in TRAIN_LENGTHS:
        max_start = len(LETTERS) - (length - 1) * 2 - 1
        for start in range(0, max_start + 1):
            letters = [LETTERS[start + i * 2] for i in range(length)]
            answer = ''.join(letters)
            group_b_items.append((letters, answer))

    idx = _dev_group(rows, seen_texts, idx, 'B', group_b_items,
                     TRAIN_TEMPLATES_UPPER, TRAIN_TEMPLATES_LOWER,
                     train_answers, used_dev_answers)

    # ---- Group C: Unseen structure, unseen phrasing ----
    # Step-3 sequences (A D G J...) — a different unseen structure from
    # Group B's step-2. Unseen phrasing templates.
    group_c_items = []
    for length in TRAIN_LENGTHS:
        max_start = len(LETTERS) - (length - 1) * 3 - 1
        for start in range(0, max_start + 1):
            letters = [LETTERS[start + i * 3] for i in range(length)]
            answer = ''.join(letters)
            group_c_items.append((letters, answer))

    idx = _dev_group(rows, seen_texts, idx, 'C', group_c_items,
                     UNSEEN_TEMPLATES_UPPER, UNSEEN_TEMPLATES_LOWER,
                     train_answers, used_dev_answers)

    # ---- Group D: Unseen repetition patterns, familiar phrasing ----
    # Genuinely unseen repetition arrangements not taught in training.
    # Training teaches: all-identical (AAA), 2+1 (AAB/ABB), sandwich (ABA),
    # alternating (ABAB), 2+2 (AABB), 3+1 (AAAB/ABBB).
    # Group D uses structures NOT taught:
    # - ABCBA: palindrome with 3 distinct letters
    # - AABBC: two pairs + singleton
    # - ABCCBA: palindrome with central pair
    # - AABC: pair + two singletons
    # - AABBCCD: three pairs + singleton
    # - AAABBC: 3+2+1 multiplicity structure
    group_d_items = []
    REPEAT_DEV_PATTERNS = [
        ('a', 'b', 'c', 'b', 'a'),     # abcba - palindrome, 3 distinct
        ('a', 'a', 'b', 'b', 'c'),     # aabbc - two pairs + singleton
        ('a', 'b', 'c', 'c', 'b', 'a'),  # abccba - palindrome with central pair
        ('a', 'a', 'b', 'c'),          # aabc - pair + two singletons
        ('a', 'a', 'b', 'b', 'c', 'c', 'd'),  # aabbccd - three pairs + singleton
        ('a', 'a', 'a', 'b', 'b', 'c'),  # aaabbc - 3+2+1 structure
    ]
    for letters in REPEAT_DEV_PATTERNS:
        answer = ''.join(letters)
        group_d_items.append((list(letters), answer))

    idx = _dev_group(rows, seen_texts, idx, 'D', group_d_items,
                     TRAIN_TEMPLATES_UPPER, TRAIN_TEMPLATES_LOWER,
                     train_answers, used_dev_answers)

    # ---- Group E: Unseen longer sequences (lengths 6-8), familiar phrasing ----
    group_e_items = []
    for length in LTRANSFER_LENGTHS:
        for start in range(0, len(LETTERS) - length + 1):
            letters = [LETTERS[start + i] for i in range(length)]
            answer = ''.join(letters)
            group_e_items.append((letters, answer))

    idx = _dev_group(rows, seen_texts, idx, 'E', group_e_items,
                     TRAIN_TEMPLATES_UPPER, TRAIN_TEMPLATES_LOWER,
                     train_answers, used_dev_answers)

    return rows


def write() -> dict[str, int]:
    OUT.mkdir(parents=True, exist_ok=True)
    train_rows, train_answers = build_training()
    dev_rows = build_development(train_answers)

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
