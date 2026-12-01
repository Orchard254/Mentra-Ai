"""Build the Mentra 2.3 consonant cluster & digraph blending dataset.

Format: <prompt> on line 1, <result> on line 2.

Train: 40 pairs x 8 phrasings = 320 examples. Eval: 20 held-out pairs.
No pair appears in more than one section. Real and non-words mixed: rule is
concatenation, not word lookup. Reversed items stay plain concatenation.

Careful with prompt words: they become training cues.

No training, no model or checkpoint change. Read-only dataset creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/character_cluster_blend'
CONSENT = 'Owner-authorized original character exercises 2026-12-01.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-2.3-cluster-blend'
STAGE = 'letters'

# Training pairs: (a, b, answer) - 40 pairs, answer = a + b (concatenation)
TRAIN_PAIRS = [
    ('sp', 'un', 'spun'), ('st', 'un', 'stun'), ('th', 'ug', 'thug'),
    ('un', 'th', 'unth'), ('dr', 'ug', 'drug'), ('ot', 'sp', 'otsp'),
    ('bl', 'ap', 'blap'), ('ch', 'ip', 'chip'), ('st', 'at', 'stat'),
    ('th', 'ip', 'thip'), ('tr', 'ap', 'trap'), ('sp', 'ot', 'spot'),
    ('tr', 'ot', 'trot'), ('ch', 'op', 'chop'), ('sn', 'op', 'snop'),
    ('th', 'at', 'that'), ('ug', 'ch', 'ugch'), ('sn', 'ap', 'snap'),
    ('dr', 'at', 'drat'), ('bl', 'ot', 'blot'), ('pl', 'in', 'plin'),
    ('fl', 'op', 'flop'), ('sh', 'un', 'shun'), ('sn', 'ip', 'snip'),
    ('fr', 'in', 'frin'), ('sh', 'ot', 'shot'), ('pl', 'ug', 'plug'),
    ('ap', 'sn', 'apsn'), ('pl', 'ot', 'plot'), ('dr', 'ip', 'drip'),
    ('cr', 'op', 'crop'), ('sp', 'at', 'spat'), ('ch', 'in', 'chin'),
    ('sh', 'in', 'shin'), ('sh', 'op', 'shop'), ('br', 'un', 'brun'),
    ('sn', 'ug', 'snug'), ('gr', 'in', 'grin'), ('cl', 'ap', 'clap'),
    ('fl', 'ip', 'flip'),
]

# Eval pairs: (prompt, answer) - 20 held-out pairs
EVAL_PAIRS = [
    ('Blend: sh + ed', 'shed'),
    ('Put ch before um', 'chum'),
    ('Glue th to ob', 'thob'),
    ('Join the parts wh and ip', 'whip'),
    ('Form a chunk: wh + um', 'whum'),
    ('Say gl then ob as one chunk', 'glob'),
    ('Combine gl + ib', 'glib'),
    ('Merge sw and ed into one chunk', 'swed'),
    ('Blend: sw + um', 'swum'),
    ('Put dr before um', 'drum'),
    ('Glue cr to ib', 'crib'),
    ('Join the parts sn and ob', 'snob'),
    ('Form a chunk: bl + ed', 'bled'),
    ('Say bl then op as one chunk', 'blop'),
    ('Combine gr + un', 'grun'),
    ('Merge sn and un into one chunk', 'snun'),
    ('Blend: fr + ap', 'frap'),
    ('Put ed before sh', 'edsh'),
    ('Glue um to cl', 'umcl'),
    ('Join the parts ob and tr', 'obtr'),
]

# 8 phrasing templates
TEMPLATES = [
    'Blend: {a} + {b}',
    'Join the parts {a} and {b}',
    'Combine {a} + {b}',
    'Put {a} before {b}',
    'Form a chunk: {a} + {b}',
    'Merge {a} and {b} into one chunk',
    'Glue {a} to {b}',
    'Say {a} then {b} as one chunk',
]


def make_doc(ident, text, split, component, family):
    storage = f'datasets/curricula/character_cluster_blend/{split}.jsonl'
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': storage,
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
    }


def build_training():
    rows = []
    idx = 0
    for a, b, answer in TRAIN_PAIRS:
        for template in TEMPLATES:
            instruction = template.format(a=a, b=b)
            text = f'{instruction}\n{answer}'
            rows.append(make_doc(f'cl-blend-train-{idx:04d}', text, 'train',
                                'character-cluster-blend', f'char:cluster:{a}:{b}'))
            idx += 1
    return rows


def build_development():
    rows = []
    idx = 0
    for prompt, answer in EVAL_PAIRS:
        text = f'{prompt}\n{answer}'
        rows.append(make_doc(f'cl-blend-dev-{idx:04d}', text, 'development',
                            'character-cluster-blend', f'char:cluster:eval:{idx}'))
        idx += 1
    return rows


def write():
    OUT.mkdir(parents=True, exist_ok=True)
    train_rows = build_training()
    dev_rows = build_development()
    (OUT / 'train.jsonl').write_text(
        '\n'.join(json.dumps(r, sort_keys=True) for r in train_rows) + '\n', encoding='utf-8')
    (OUT / 'development.jsonl').write_text(
        '\n'.join(json.dumps(r, sort_keys=True) for r in dev_rows) + '\n', encoding='utf-8')
    return {'train': len(train_rows), 'development': len(dev_rows)}


if __name__ == '__main__':
    print(json.dumps(write(), sort_keys=True))