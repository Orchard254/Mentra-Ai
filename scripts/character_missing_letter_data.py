"""Build the V1 character-missing-letter dataset (identify missing alphabet letters).

Teaches Mentra to identify which letter is missing from an alphabet sequence.
Examples:
  "Which UPPERCASE letter is missing: _ B C D?" -> "A"
  "Which lowercase letter is missing: _ b c d?" -> "a"

Training uses consecutive sequences (A B C _ E). Development uses non-consecutive
skip-pattern sequences (A C E _ I) to test structural generalisation beyond the
training sequence structure.

Covers all 26 letters as the missing letter, in multiple positions and sequence
lengths. Uses concatenated output without commas.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_missing_letter'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-missing-letter'
STAGE = 'letters'

LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Sequence lengths: 4 to 7 letters with one missing
SEQ_LENGTHS = [4, 5, 6, 7]

# Training phrasings per case (7 diverse phrasings each).
# Uppercase templates include "UPPERCASE" word; lowercase templates include
# "lowercase" word. This ensures normalized text differs between cases after
# casefolding (validate_documents requires unique casefolded text).
TRAIN_TEMPLATES_UPPER = [
    'Which UPPERCASE letter is missing: {SEQ_WITH_GAP}?',
    'Complete the UPPERCASE sequence: {SEQ_WITH_GAP}',
    'Missing UPPERCASE letter in {SEQ_WITH_GAP}:',
    'Fill in the UPPERCASE blank: {SEQ_WITH_GAP}',
    'The missing UPPERCASE letter in {SEQ_WITH_GAP} is:',
    'Identify the missing UPPERCASE letter: {SEQ_WITH_GAP}',
]

TRAIN_TEMPLATES_LOWER = [
    'Which lowercase letter is missing: {SEQ_WITH_GAP}?',
    'Complete the lowercase sequence: {SEQ_WITH_GAP}',
    'Missing lowercase letter in {SEQ_WITH_GAP}:',
    'Fill in the lowercase blank: {SEQ_WITH_GAP}',
    'The missing lowercase letter in {SEQ_WITH_GAP} is:',
    'Identify the missing lowercase letter: {SEQ_WITH_GAP}',
]

# Held-out phrasings for transfer (unseen sentence structure, case-distinguishing)
HELDOUT_TEMPLATES_UPPER = [
    'Tell me the missing UPPERCASE letter: {SEQ_WITH_GAP}',
]

HELDOUT_TEMPLATES_LOWER = [
    'Tell me the missing lowercase letter: {SEQ_WITH_GAP}',
]


def _make_sequence(start: int, length: int, missing_idx: int, step: int = 1) -> tuple[str, str, str, str]:
    """Build an alphabet sequence with one letter missing.

    step=1: consecutive letters (A B C D) — used for training.
    step=2: every-other-letter sequence (A C E G) — used for development
            to test structural generalisation to unfamiliar sequence patterns.

    Returns:
        seq_display: letters separated by spaces with the missing letter shown as _
        missing_letter: the missing letter (lowercase)
        before: letter before the gap (or empty if gap is first)
        after: letter after the gap (or empty if gap is last)
    """
    letters = [LETTERS[start + i * step] for i in range(length)]
    missing_letter = letters[missing_idx]
    display_letters = list(letters)
    display_letters[missing_idx] = '_'
    seq_display = ' '.join(display_letters)
    before = letters[missing_idx - 1] if missing_idx > 0 else ''
    after = letters[missing_idx + 1] if missing_idx < length - 1 else ''
    return seq_display, missing_letter, before, after


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_missing_letter/{split}.jsonl'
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
    """Build training rows covering all 26 letters as missing letters.

    Uses consecutive sequences (step=1). For each sequence length (4-7) and
    each valid (start, missing_idx) combo, generates phrasings per case.

    The "between" template is skipped when BEFORE or AFTER is empty (missing
    letter at sequence boundary) to avoid invalid questions like
    "What letter comes between and B?".

    Different combos can yield identical text (e.g. A B _ D and B _ D E both
    give gap context "B _ D" with missing "C"). Duplicates are skipped so every
    row has unique normalized text, as required by validate_documents.
    """
    rows = []
    idx = 0
    seen_texts: set[str] = set()

    # Training templates that require BEFORE and AFTER (skip if either is empty)
    TEMPLATES_NEEDING_CONTEXT_UPPER = [
        ('What UPPERCASE letter comes between {BEFORE} and {AFTER}?', True),
    ]
    TEMPLATES_NEEDING_CONTEXT_LOWER = [
        ('What lowercase letter comes between {BEFORE} and {AFTER}?', True),
    ]

    SIMPLE_TEMPLATES_UPPER = [t for t in TRAIN_TEMPLATES_UPPER if '{BEFORE}' not in t]
    SIMPLE_TEMPLATES_LOWER = [t for t in TRAIN_TEMPLATES_LOWER if '{BEFORE}' not in t]

    for length in SEQ_LENGTHS:
        for start in range(0, len(LETTERS) - length + 1):
            for missing_idx in range(length):
                seq_display, missing_letter, before, after = \
                    _make_sequence(start, length, missing_idx, step=1)

                # Uppercase version
                seq_upper = seq_display.upper()
                before_upper = before.upper()
                after_upper = after.upper()
                ans_upper = missing_letter.upper()

                # Simple templates (no BEFORE/AFTER needed)
                for template in SIMPLE_TEMPLATES_UPPER:
                    instruction = template.format(SEQ_WITH_GAP=seq_upper)
                    text = f'{instruction}\n{ans_upper}'
                    if _norm(text) in seen_texts:
                        continue
                    seen_texts.add(_norm(text))
                    rows.append(make_doc(
                        f'char-missing-train-upper-{start}-{length}-{missing_idx}-{idx:03d}',
                        text, 'train', 'character-generation',
                        f'char:missing:{length}:{start}:{missing_idx}',
                    ))
                    idx += 1

                # Between template (only when both BEFORE and AFTER exist)
                if before_upper and after_upper:
                    for template, _ in TEMPLATES_NEEDING_CONTEXT_UPPER:
                        instruction = template.format(
                            SEQ_WITH_GAP=seq_upper,
                            BEFORE=before_upper,
                            AFTER=after_upper,
                        )
                        text = f'{instruction}\n{ans_upper}'
                        if _norm(text) in seen_texts:
                            continue
                        seen_texts.add(_norm(text))
                        rows.append(make_doc(
                            f'char-missing-train-upper-{start}-{length}-{missing_idx}-{idx:03d}',
                            text, 'train', 'character-generation',
                            f'char:missing:{length}:{start}:{missing_idx}',
                        ))
                        idx += 1

                # Lowercase version
                seq_lower = seq_display
                before_lower = before
                after_lower = after
                ans_lower = missing_letter

                # Simple templates (no BEFORE/AFTER needed)
                for template in SIMPLE_TEMPLATES_LOWER:
                    instruction = template.format(SEQ_WITH_GAP=seq_lower)
                    text = f'{instruction}\n{ans_lower}'
                    if _norm(text) in seen_texts:
                        continue
                    seen_texts.add(_norm(text))
                    rows.append(make_doc(
                        f'char-missing-train-lower-{start}-{length}-{missing_idx}-{idx:03d}',
                        text, 'train', 'character-generation',
                        f'char:missing:{length}:{start}:{missing_idx}',
                    ))
                    idx += 1

                # Between template (only when both BEFORE and AFTER exist)
                if before_lower and after_lower:
                    for template, _ in TEMPLATES_NEEDING_CONTEXT_LOWER:
                        instruction = template.format(
                            SEQ_WITH_GAP=seq_lower,
                            BEFORE=before_lower,
                            AFTER=after_lower,
                        )
                        text = f'{instruction}\n{ans_lower}'
                        if _norm(text) in seen_texts:
                            continue
                        seen_texts.add(_norm(text))
                        rows.append(make_doc(
                            f'char-missing-train-lower-{start}-{length}-{missing_idx}-{idx:03d}',
                            text, 'train', 'character-generation',
                            f'char:missing:{length}:{start}:{missing_idx}',
                        ))
                        idx += 1

    return rows


def build_development() -> list[dict]:
    """Build development rows using non-consecutive skip-pattern sequences.

    Uses step=2 sequences (A C E G I) with one missing letter, which is a
    genuinely different sequence structure from training's consecutive sequences.
    This tests structural generalisation, not just prompt-phrasing transfer.

    Held-out phrasings (case-distinguishing) are used for all dev rows.
    """
    rows = []
    idx = 0
    seen_texts: set[str] = set()

    for length in SEQ_LENGTHS:
        # For step=2, the last valid start must allow start + (length-1)*2 <= 25
        max_start = len(LETTERS) - (length - 1) * 2 - 1
        for start in range(0, max_start + 1):
            for missing_idx in range(length):
                seq_display, missing_letter, before, after = \
                    _make_sequence(start, length, missing_idx, step=2)

                # Uppercase version (held-out phrasing)
                seq_upper = seq_display.upper()
                instruction = HELDOUT_TEMPLATES_UPPER[0].format(SEQ_WITH_GAP=seq_upper)
                text = f'{instruction}\n{missing_letter.upper()}'
                if _norm(text) in seen_texts:
                    continue
                seen_texts.add(_norm(text))
                rows.append(make_doc(
                    f'char-missing-dev-upper-{start}-{length}-{missing_idx}-{idx:03d}',
                    text, 'development', 'character-generation',
                    f'char:missing-step2:{length}:{start}:{missing_idx}',
                ))
                idx += 1

                # Lowercase version (held-out phrasing)
                instruction = HELDOUT_TEMPLATES_LOWER[0].format(SEQ_WITH_GAP=seq_display)
                text = f'{instruction}\n{missing_letter}'
                if _norm(text) in seen_texts:
                    continue
                seen_texts.add(_norm(text))
                rows.append(make_doc(
                    f'char-missing-dev-lower-{start}-{length}-{missing_idx}-{idx:03d}',
                    text, 'development', 'character-generation',
                    f'char:missing-step2:{length}:{start}:{missing_idx}',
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
