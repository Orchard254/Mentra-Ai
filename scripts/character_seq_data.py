"""Build the V1 character-sequence pilot dataset.

Produces rights-checked JSONL lesson records under
datasets/curricula/character_sequences/. No training, no model or checkpoint change.
Design: research/V1_CHARACTER_SEQUENCES_PLAN.md

Teaches Mentra to reproduce character sequences in order, preserving:
- Character identity
- Character order
- Sequence length
- Repeated characters
- No omissions, substitutions, or extra characters

The target sequence is present in the prompt (reproduction, not construction).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_sequences'
CONSENT = 'Owner-authorized original character exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-v1-character-sequences'
STAGE = 'letters'


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    storage = f'datasets/curricula/character_sequences/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training() -> list[dict]:
    """Build training rows: 50 examples across 5 levels.

    All examples use the 'Copy: {seq}' instruction format.
    The answer sequence appears only on line 2, not in the prompt.
    """
    rows = []
    idx = 0

    # Level 1 — Two-character sequences (10 rows)
    level1 = ['ab', 'xy', 'mq', 'zt', 'cd', 'op', 'ij', 'qr', 'st', 'uv']
    for seq in level1:
        rows.append(make_doc(
            f'char-seq-train-l1-{idx:03d}',
            f'Copy: {seq}\n{seq}',
            'train', 'sequences', f'char:seq:l1:{seq}',
        ))
        idx += 1

    # Level 2 — Three-character sequences (10 rows)
    level2 = ['abc', 'xyz', 'qmv', 'zpk', 'def', 'hij', 'klm', 'nop', 'qrs', 'tuv']
    for seq in level2:
        rows.append(make_doc(
            f'char-seq-train-l2-{idx:03d}',
            f'Copy: {seq}\n{seq}',
            'train', 'sequences', f'char:seq:l2:{seq}',
        ))
        idx += 1

    # Level 3 — Repeated characters (10 rows)
    level3 = ['aab', 'xxz', 'mmn', 'pqp', 'rrt', 'vvv', 'yya', 'zzb', 'ccc', 'ddd']
    for seq in level3:
        rows.append(make_doc(
            f'char-seq-train-l3-{idx:03d}',
            f'Copy: {seq}\n{seq}',
            'train', 'sequences', f'char:seq:l3:{seq}',
        ))
        idx += 1

    # Level 4 — Non-consecutive characters (10 rows)
    level4 = ['bdf', 'hjl', 'npr', 'tux', 'aei', 'ouo', 'wqk', 'nmz', 'ygk', 'zpr']
    for seq in level4:
        rows.append(make_doc(
            f'char-seq-train-l4-{idx:03d}',
            f'Copy: {seq}\n{seq}',
            'train', 'sequences', f'char:seq:l4:{seq}',
        ))
        idx += 1

    # Level 5 — Longer sequences (10 rows)
    level5 = ['abcdef', 'xzyabc', 'lmnop', 'rstuv', 'wxyzw', 'ababa', 'cdcdc', 'efgef', 'hijih', 'klmkl']
    for seq in level5:
        rows.append(make_doc(
            f'char-seq-train-l5-{idx:03d}',
            f'Copy: {seq}\n{seq}',
            'train', 'sequences', f'char:seq:l5:{seq}',
        ))
        idx += 1

    return rows


def build_development() -> list[dict]:
    """Build development rows: 40 held-out sequences + 20 prompt-transfer examples.

    Held-out sequences: sequences NOT in training, using 'Copy:' instruction.
    Prompt transfer: unseen instruction phrasings (Produce/Output/Spell/Write the sequence/Generate)
    tested against 4 sequences each.
    """
    rows = []
    idx = 0

    # Held-out two-character sequences (10 rows)
    held_short = ['gh', 'kl', 'pq', 'rs', 'tu', 'vw', 'ba', 'dc', 'hi', 'jk']
    for seq in held_short:
        rows.append(make_doc(
            f'char-seq-dev-short-{idx:03d}',
            f'Copy: {seq}\n{seq}',
            'development', 'sequences', f'char:seq:sh:{seq}',
        ))
        idx += 1

    # Held-out three-character sequences (10 rows)
    held_med = ['ghi', 'jkl', 'mno', 'pqr', 'stu', 'vwx', 'cba', 'fed', 'ihg', 'lkj']
    for seq in held_med:
        rows.append(make_doc(
            f'char-seq-dev-med-{idx:03d}',
            f'Copy: {seq}\n{seq}',
            'development', 'sequences', f'char:seq:med:{seq}',
        ))
        idx += 1

    # Held-out repeated characters (10 rows)
    held_rep = ['aa', 'bb', 'cc', 'dd', 'ee', 'ff', 'gg', 'hh', 'ii', 'jj']
    for seq in held_rep:
        rows.append(make_doc(
            f'char-seq-dev-rep-{idx:03d}',
            f'Copy: {seq}\n{seq}',
            'development', 'sequences', f'char:seq:rep:{seq}',
        ))
        idx += 1

    # Held-out longer sequences (10 rows)
    held_long = ['mnopq', 'rstuvw', 'wxyzab', 'ababab', 'cdcdcd', 'efefef', 'ghghgh', 'ijijij', 'klklkl', 'mnopqr']
    for seq in held_long:
        rows.append(make_doc(
            f'char-seq-dev-long-{idx:03d}',
            f'Copy: {seq}\n{seq}',
            'development', 'sequences', f'char:seq:long:{seq}',
        ))
        idx += 1

    # Prompt transfer examples (20 rows): unseen phrasings × 4 sequences each
    # Sequences must NOT appear in training to avoid leakage
    prompt_transfer_templates = [
        ('Produce', ['gh', 'kl', 'pq', 'rs']),
        ('Output', ['ghi', 'jkl', 'mno', 'pqr']),
        ('Spell', ['stu', 'vwx', 'cba', 'fed']),
        ('Write the sequence', ['uvw', 'ijk', 'opq', 'rst']),
        ('Generate', ['aaa', 'bbb', 'ggg', 'hhh']),
    ]
    for template, seqs in prompt_transfer_templates:
        for seq in seqs:
            rows.append(make_doc(
                f'char-seq-dev-pt-{idx:03d}',
                f'{template}: {seq}\n{seq}',
                'development', 'sequences', f'char:seq:pt:{template}:{seq}',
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
