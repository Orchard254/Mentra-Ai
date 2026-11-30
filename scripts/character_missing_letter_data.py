"""Build the V1 character-missing-letter dataset (identify missing alphabet letters).

Teaches Mentra to identify which letter is missing from an alphabet sequence.
Examples:
  "Which letter is missing: A B C E F G" -> "D"
  "Complete the sequence: A B C _ E F G" -> "D"
  "Missing letter in A B C D F G:" -> "E"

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

# Sequence lengths: 4 to 7 consecutive letters with one missing
SEQ_LENGTHS = [4, 5, 6, 7]

# Starting positions: cover all possible missing letters
# For a sequence of length L starting at position s, the missing letter can be
# at any position within the sequence. We cover all (start, missing_idx) combos.

# Training phrasings per direction (7 diverse phrasings)
TRAIN_TEMPLATES = [
    'Which letter is missing: {SEQ}?',
    'Complete the sequence: {SEQ_WITH_GAP}',
    'Missing letter in {SEQ_WITH_GAP}:',
    'What letter comes between {BEFORE} and {AFTER}?',
    'Fill in the blank: {SEQ_WITH_GAP}',
    'The missing letter in {SEQ_WITH_GAP} is:',
    'Identify the missing letter: {SEQ_WITH_GAP}',
]

# Held-out phrasings for transfer (unseen sentence structure)
HELDOUT_TEMPLATES = [
    'Tell me the missing letter: {SEQ_WITH_GAP}',
]


def _make_sequence(start: int, length: int, missing_idx: int) -> tuple[str, str, str, str, str]:
    """Build an alphabet sequence with one letter missing.

    Returns:
        seq_display: letters separated by spaces with the missing letter shown as _
        seq_answer: the missing letter
        before: letter before the gap (or empty if gap is first)
        after: letter after the gap (or empty if gap is last)
        seq_compact: letters separated by spaces without the missing letter
    """
    letters = [LETTERS[start + i] for i in range(length)]
    missing_letter = letters[missing_idx]
    display_letters = list(letters)
    display_letters[missing_idx] = '_'
    seq_display = ' '.join(display_letters)
    seq_compact = ' '.join(l for i, l in enumerate(letters) if i != missing_idx)
    before = letters[missing_idx - 1] if missing_idx > 0 else ''
    after = letters[missing_idx + 1] if missing_idx < length - 1 else ''
    return seq_display, missing_letter.upper(), before.upper(), after.upper(), seq_compact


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


def build_training() -> list[dict]:
    """Build training rows covering all 26 letters as missing letters.

    For each sequence length (4-7) and each valid (start, missing_idx) combo,
    generates 7 training phrasings. Covers every letter as the missing letter
    across multiple positions and sequence lengths.

    Total: sum over lengths of (valid_combos * 7 phrasings * 2 cases)
    """
    rows = []
    idx = 0

    for length in SEQ_LENGTHS:
        for start in range(0, len(LETTERS) - length + 1):
            for missing_idx in range(length):
                seq_display, missing_letter, before, after, seq_compact = \
                    _make_sequence(start, length, missing_idx)

                # Uppercase version
                for template_idx in range(len(TRAIN_TEMPLATES)):
                    template = TRAIN_TEMPLATES[template_idx]
                    instruction = template.format(
                        SEQ=seq_display.upper().replace('_', '_'),
                        SEQ_WITH_GAP=seq_display.upper(),
                        BEFORE=before,
                        AFTER=after,
                    )
                    text = f'{instruction}\\n{missing_letter}'
                    rows.append(make_doc(
                        f'char-missing-train-upper-{start}-{length}-{missing_idx}-{idx:03d}',
                        text, 'train', 'character-generation',
                        f'char:missing:{length}:{start}:{missing_idx}',
                    ))
                    idx += 1

                # Lowercase version
                seq_display_lower, missing_letter_lower, before_lower, after_lower, _ = \
                    _make_sequence(start, length, missing_idx)
                for template_idx in range(len(TRAIN_TEMPLATES)):
                    template = TRAIN_TEMPLATES[template_idx]
                    instruction = template.format(
                        SEQ=seq_display_lower.replace('_', '_'),
                        SEQ_WITH_GAP=seq_display_lower,
                        BEFORE=before_lower,
                        AFTER=after_lower,
                    )
                    text = f'{instruction}\\n{missing_letter_lower}'
                    rows.append(make_doc(
                        f'char-missing-train-lower-{start}-{length}-{missing_idx}-{idx:03d}',
                        text, 'train', 'character-generation',
                        f'char:missing:{length}:{start}:{missing_idx}',
                    ))
                    idx += 1

    return rows


def build_development() -> list[dict]:
    """Build development rows: same combos, held-out phrasing for transfer testing."""
    rows = []
    idx = 0

    for length in SEQ_LENGTHS:
        for start in range(0, len(LETTERS) - length + 1):
            for missing_idx in range(length):
                seq_display, missing_letter, before, after, _ = \
                    _make_sequence(start, length, missing_idx)

                # Uppercase version (held-out phrasing)
                instruction = HELDOUT_TEMPLATES[0].format(SEQ_WITH_GAP=seq_display.upper())
                text = f'{instruction}\\n{missing_letter}'
                rows.append(make_doc(
                    f'char-missing-dev-upper-{start}-{length}-{missing_idx}-{idx:03d}',
                    text, 'development', 'character-generation',
                    f'char:missing:{length}:{start}:{missing_idx}',
                ))
                idx += 1

                # Lowercase version (held-out phrasing)
                seq_display_lower, missing_letter_lower, _, _, _ = \
                    _make_sequence(start, length, missing_idx)
                instruction = HELDOUT_TEMPLATES[0].format(SEQ_WITH_GAP=seq_display_lower)
                text = f'{instruction}\\n{missing_letter_lower}'
                rows.append(make_doc(
                    f'char-missing-dev-lower-{start}-{length}-{missing_idx}-{idx:03d}',
                    text, 'development', 'character-generation',
                    f'char:missing:{length}:{start}:{missing_idx}',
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
