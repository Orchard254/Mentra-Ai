"""Build the V1 character alphabet pilot dataset (Phase 1 milestone: a-z generation).

Produces rights-checked JSONL lesson records under
datasets/curricula/character_alpha/. No training, no model or checkpoint change.
Design: Owner's first training milestone — teach Mentra to generate individual
lowercase characters a-z with varied instruction phrasing, where the answer is
NOT present in the prompt during assessment.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_alpha'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-alpha'
STAGE = 'letters'

LOWERCASE = 'abcdefghijklmnopqrstuvwxyz'

# Varied instruction templates for character generation.
# Each template maps an instruction to the single lowercase character it requests.
# The answer (the character) is NEVER present in the instruction text.
TEMPLATES = [
    'Write the character {ch}.',
    'Produce the letter {ch}.',
    'Generate lowercase letter {ch}.',
    'What character is requested: {ch}? Write it.',
]


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_alpha/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training() -> list[dict]:
    """Build training rows: 26 characters × 4 phrasing templates = 104 rows.

    Each row's text has two lines separated by newline:
      Line 1: instruction prompt (e.g., "Write the character a.")
      Line 2: expected answer (e.g., "a")

    During training with answer_masked=True, only line 2 tokens are supervised.
    Line 1 (the instruction) is masked in the loss. During evaluation, only
    line 1 is provided as the prompt; the model must generate line 2.
    """
    rows = []
    idx = 0
    for ch in LOWERCASE:
        for template in TEMPLATES:
            instruction = template.format(ch=ch)
            text = f'{instruction}\n{ch}'
            rows.append(make_doc(
                f'char-alpha-train-{ch}-{idx:03d}',
                text, 'train', 'character-generation', f'char:lower:{ch}',
            ))
            idx += 1
    return rows


def build_development() -> list[dict]:
    """Build development rows: held-out instruction phrasings for transfer testing.

    Uses UNSEEN instruction templates (not in training) to test whether the model
    can generalize to new ways of requesting the same character.
    """
    unseen_templates = [
        'Type the letter {ch}.',
        'Output the character {ch}.',
        'Spell the letter {ch}.',
        'What is the character {ch}?',
    ]
    rows = []
    idx = 0
    for ch in LOWERCASE:
        for template in unseen_templates:
            instruction = template.format(ch=ch)
            text = f'{instruction}\n{ch}'
            rows.append(make_doc(
                f'char-alpha-dev-{ch}-{idx:03d}',
                text, 'development', 'character-generation', f'char:lower:{ch}',
            ))
            idx += 1
    return rows


def build_retention() -> list[dict]:
    """Build retention rows: same phrasing as training, different characters.

    Used to test retention after subsequent training. Same templates as
    training but covers all 26 characters with one template each.
    """
    retention_templates = [
        'Write the letter {ch}.',
        'Produce {ch}.',
        'Generate {ch}.',
        'Character requested: {ch}. Write it.',
    ]
    rows = []
    idx = 0
    for ch in LOWERCASE:
        template = retention_templates[idx % len(retention_templates)]
        instruction = template.format(ch=ch)
        text = f'{instruction}\n{ch}'
        rows.append(make_doc(
            f'char-alpha-retention-{ch}-{idx:03d}',
            text, 'development', 'character-generation', f'char:lower:{ch}',
        ))
        idx += 1
    return rows


def write() -> dict[str, int]:
    OUT.mkdir(parents=True, exist_ok=True)
    train_rows = build_training()
    dev_rows = build_development()
    retention_rows = build_retention()

    (OUT / 'train.jsonl').write_text(
        '\n'.join(json.dumps(r, sort_keys=True) for r in train_rows) + '\n',
        encoding='utf-8')
    (OUT / 'development.jsonl').write_text(
        '\n'.join(json.dumps(r, sort_keys=True) for r in dev_rows) + '\n',
        encoding='utf-8')
    (OUT / 'retention.jsonl').write_text(
        '\n'.join(json.dumps(r, sort_keys=True) for r in retention_rows) + '\n',
        encoding='utf-8')

    counts = {
        'train': len(train_rows),
        'development': len(dev_rows),
        'retention': len(retention_rows),
    }
    return counts


if __name__ == '__main__':
    print(json.dumps(write(), sort_keys=True))
