"""Build random-copy dataset v3: 25-30 phrasings, random per row, string position varied.

Train: 20k strings (2-8 letters) × 1 random phrasing = ~20k rows (but infinite generation).
Dev: 1k unseen (2-5), 500 longer (6-8), 500 seen+held-out phrasing.

No training, no checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/random_copy_v3'
CONSENT = 'Owner-authorized synthetic copy exercises 2026-12-01.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-random-copy-v3'
STAGE = 'letters'

random.seed(42)
LETTERS = 'abcdefghijklmnopqrstuvwxyz'

def rand_str(length: int) -> str:
    return ''.join(random.choice(LETTERS) for _ in range(length))


# 30 diverse training phrasings - varying string position, structure
TRAIN_PHRASES = [
    'Copy: {w}.',
    'Copy the word {w}.',
    'Repeat: {w}.',
    'Write {w} again.',
    'Output: {w}.',
    'Echo {w}.',
    'Duplicate {w}.',
    'Same as {w}.',
    '{w} -> copy.',
    'Copy this: {w}.',
    'Write out: {w}.',
    'The word is {w}. Copy it.',
    'Please copy {w}.',
    '{w} | copy.',
    'Your task: copy {w}.',
    '{w} (copy this).',
    'Repeat after me: {w}.',
    'Write the string {w}.',
    'Copy the string: {w}.',
    '{w} - duplicate it.',
    'Make a copy of {w}.',
    'Reproduce: {w}.',
    'Type: {w}.',
    'Write down: {w}.',
    'The text: {w}. Copy.',
    '{w} --> copy.',
    'Make it again: {w}.',
    'Produce: {w}.',
    'Output the string {w}.',
    'Copy {w} exactly.',
    'Your turn: copy {w}.',
]

# 6+ held-out phrasings with different structure
HELDOUT_PHRASES = [
    'Copy the word {w} exactly.',
    'Repeat {w} verbatim.',
    'The string {w} should be copied.',
    'Copy {w} -> {w}.',
    'Transcribe: {w}.',
    'Make an exact copy of {w}.',
    'Write {w} as is.',
    'The copy of {w} is {w}.',
]

# Generate unique strings for training (20k, lengths 2-8)
def gen_unique_strings(n, min_len=2, max_len=8, exclude=set()):
    strings = set()
    while len(strings) < n:
        length = random.randint(min_len, max_len)
        s = ''.join(random.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(length))
        if s not in exclude:
            strings.add(s)
    return strings


def make_doc(ident, text, split, component, family):
    storage = f'datasets/curricula/random_copy_v3/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def write():
    OUT.mkdir(parents=True, exist_ok=True)
    
    # Generate training strings (20k, lengths 2-8)
    train_strings = gen_unique_strings(20000, 2, 8)
    # deterministic: sort before assigning records + sampling (set order not guaranteed across processes)
    train_strings = sorted(train_strings)
    
    # Generate dev strings
    # Type A: 1000 unseen (2-5) ; sorted for cross-process determinism
    unseen_strings = sorted(gen_unique_strings(1000, 2, 5, set(train_strings)))
    # Type B: 500 longer (6-8) ; sorted
    longer_strings = sorted(gen_unique_strings(500, 6, 8, set(train_strings)))
    # Type C: 1000 seen strings (for phrasing generalization)
    seen_sample = random.sample(train_strings, 1000)
    
    # Build training rows - one random phrasing per string
    train_rows = []
    for i, w in enumerate(train_strings):
        phrase = random.choice(TRAIN_PHRASES)
        instruction = phrase.format(w=w)
        text = f'{instruction}\n{w}'
        train_rows.append(make_doc(f'rc3-train-{i:06d}', text, 'train',
                            'character-copy', f'char:copy:{w}'))
    
    # Build dev rows
    dev_rows = []
    idx = 0
    # Unseen strings, held-out phrasing
    for w in unseen_strings:
        for phrase in HELDOUT_PHRASES:
            instruction = phrase.format(w=w)
            text = f'{instruction}\n{w}'
            dev_rows.append(make_doc(f'rc3-dev-unseen-{idx:05d}', text, 'development',
                                    'character-copy', f'char:copy:unseen:{w}'))
            idx += 1
    # Longer strings, held-out phrasing
    for w in longer_strings:
        for phrase in HELDOUT_PHRASES:
            instruction = phrase.format(w=w)
            text = f'{instruction}\n{w}'
            dev_rows.append(make_doc(f'rc3-dev-longer-{idx:05d}', text, 'development',
                                    'character-copy', f'char:copy:longer:{w}'))
            idx += 1
    # Seen strings, held-out phrasing (phrasing generalization)
    for w in seen_sample:
        for phrase in HELDOUT_PHRASES:
            instruction = phrase.format(w=w)
            text = f'{instruction}\n{w}'
            dev_rows.append(make_doc(f'rc3-dev-seenhp-{idx:05d}', text, 'development',
                                    'character-copy', f'char:copy:seenhp:{w}'))
            idx += 1
    
    # Write
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'train.jsonl').write_text(
        '\n'.join(json.dumps(r, sort_keys=True) for r in train_rows) + '\n', encoding='utf-8')
    (OUT / 'development.jsonl').write_text(
        '\n'.join(json.dumps(r, sort_keys=True) for r in dev_rows) + '\n', encoding='utf-8')
    
    meta = {
        'n_train_strings': len(train_strings),
        'n_unseen_dev': len(unseen_strings),
        'n_longer_dev': len(longer_strings),
        'n_seenhp_dev': len(seen_sample),
        'train_strings_sample': list(train_strings)[:10],
        'unseen_sample': list(unseen_strings)[:10],
        'longer_sample': list(longer_strings)[:10],
    }
    (OUT / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    
    return {'train': len(train_rows), 'development': len(dev_rows)}


if __name__ == '__main__':
    print(json.dumps(write(), sort_keys=True))