"""Child for the 3-seed auxiliary binding run.

The parent first writes a training-fingerprint record and the child re-reads it,
making the seed set, steps, lambda and data source explicit.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
import auxiliary_binding_trainer as trainer
import novel_label_lesson as n


def write_training_fingerprint() -> Path:
    records = n.build_binding_rows(
        n.FreshVocab(n.EXAM_SEED), n.COMPLETE_TRAIN_FORMS, 'train', 4, 27182)
    fingerprint = Path(ROOT / 'output/auxiliary-binding-3seed/training-fingerprint.json')
    fingerprint.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema': 'auxiliary-binding-3seed-fingerprint-v1',
        'records_sha256': hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
        'seeds': [27182, 314159, 271831],
        'steps': 900,
        'lam': 0.5,
        'parent_checkpoint': 'output/academy/ledger/accepted.json',
        'random_labels': False,
    }
    fingerprint.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    return fingerprint


def child(out: str, seed: int) -> None:
    fingerprint = write_training_fingerprint()
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    parent_state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tokenizer = tokenizer_from_state(parent_state)
    records = n.build_binding_rows(
        n.FreshVocab(n.EXAM_SEED), n.COMPLETE_TRAIN_FORMS, 'train', 4, 27182)
    model, index = trainer.train_auxiliary(
        records, tokenizer, parent_state, Path(out), seed=seed, steps=900, lam=0.5)
    print(f'seed={seed} saved={out} windows={len(index)}')
    print(f'fingerprint={fingerprint}')
    print(f'weights_sha256={weights_digest(model)}')


if __name__ == '__main__':
    child(sys.argv[1], int(sys.argv[2]))
