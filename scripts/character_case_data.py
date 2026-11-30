"""Build the V1 character-case dataset (complete foundations).

Teaches Mentra uppercase vs lowercase for all 26 letters, plus space and
punctuation generation. Simple phrasings using standard 'uppercase'/
'lowercase' vocabulary only.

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

# All 26 letters
LETTERS = 'abcdefghijklmnopqrstuvwxyz'

# Punctuation characters
PUNCTUATION = '. , ? !'

# Space is intentionally excluded from training: the answer-masked format
# cannot supervise a whitespace-only answer (it gets stripped to empty).
# Space is tested in retention only (expect failure, informs next step).
SPACE = None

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
    """Build training rows.

    Uppercase generation: 26 letters × 1 template = 26 rows
    Lowercase generation: 26 letters × 1 template = 26 rows
    Space: 1 row
    Punctuation: 4 characters × 1 template = 4 rows
    Total: 57 rows
    """
    rows = []
    idx = 0

    # Uppercase generation (A-Z)
    for ch in LETTERS:
        CH = ch.upper()
        template = TRAIN_TEMPLATES[0]  # 'Write uppercase {CH}.'
        instruction = template.format(ch=ch, CH=CH)
        text = f'{instruction}\n{CH}'
        rows.append(make_doc(
            f'char-case-train-upper-{ch}-{idx:03d}',
            text, 'train', 'character-generation', f'char:upper:{ch}',
        ))
        idx += 1

    # Lowercase generation (a-z)
    for ch in LETTERS:
        template = TRAIN_TEMPLATES[1]  # 'Write lowercase {ch}.'
        instruction = template.format(ch=ch, CH=ch.upper())
        text = f'{instruction}\n{ch}'
        rows.append(make_doc(
            f'char-case-train-lower-{ch}-{idx:03d}',
            text, 'train', 'character-generation', f'char:lower:{ch}',
        ))
        idx += 1

    # Punctuation generation
    for p in PUNCTUATION.split():
        instruction = f'Write the {_punct_name(p)}.'
        text = f'{instruction}\n{p}'
        rows.append(make_doc(
            f'char-case-train-punct-{p}-{idx:03d}',
            text, 'train', 'character-generation', f'char:punct:{p}',
        ))
        idx += 1

    return rows


def build_development() -> list[dict]:
    """Build development rows: SAME letters/chars, unseen phrasings.

    Tests phrasing transfer on characters already taught.
    Total: 56 rows (26 upper + 26 lower + 4 punct).
    """
    rows = []
    idx = 0

    # Uppercase transfer
    for ch in LETTERS:
        CH = ch.upper()
        template = HELDOUT_TEMPLATES[0]  # 'Type uppercase {CH}.'
        instruction = template.format(ch=ch, CH=CH)
        text = f'{instruction}\n{CH}'
        rows.append(make_doc(
            f'char-case-dev-upper-{ch}-{idx:03d}',
            text, 'development', 'character-generation', f'char:upper:{ch}',
        ))
        idx += 1

    # Lowercase transfer
    for ch in LETTERS:
        template = HELDOUT_TEMPLATES[1]  # 'Type lowercase {ch}.'
        instruction = template.format(ch=ch, CH=ch.upper())
        text = f'{instruction}\n{ch}'
        rows.append(make_doc(
            f'char-case-dev-lower-{ch}-{idx:03d}',
            text, 'development', 'character-generation', f'char:lower:{ch}',
        ))
        idx += 1

    # Punctuation transfer
    for p in PUNCTUATION.split():
        instruction = f'Type the {_punct_name(p)}.'
        text = f'{instruction}\n{p}'
        rows.append(make_doc(
            f'char-case-dev-punct-{p}-{idx:03d}',
            text, 'development', 'character-generation', f'char:punct:{p}',
        ))
        idx += 1

    return rows


def _punct_name(p: str) -> str:
    names = {'.': 'period', ',': 'comma', '?': 'question mark', '!': 'exclamation mark'}
    return names.get(p, p)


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
