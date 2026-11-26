"""Child for the 3-seed auxiliary binding run.

It re-reads the single training fingerprint and verifies its expected data,
parent checkpoint, seed, steps, and loss configuration before training.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state, weights_digest
import auxiliary_binding_trainer as trainer
import novel_label_lesson as n

SEEDS = (27182, 314159, 271831)
STEPS = 900
LAM = 0.5


def verify_fingerprint(seed: int) -> None:
    fingerprint_path = ROOT / 'output/auxiliary-binding-3seed/training-fingerprint.json'
    fingerprint = json.loads(fingerprint_path.read_text())
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    parent_state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    records = trainer.build_training_records(parent_state, seed)
    expected_sha = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    ledger_sha = hashlib.sha256((ROOT / 'output/academy/ledger/accepted.json').read_bytes()).hexdigest()
    entry = fingerprint['records_by_seed'][str(seed)]
    assert fingerprint['schema'] == 'auxiliary-binding-3seed-fingerprint-v1'
    assert entry['sha256'] == expected_sha
    assert entry['count'] == len(records)
    assert tuple(fingerprint['seeds']) == SEEDS
    assert fingerprint['steps'] == STEPS
    assert fingerprint['lam'] == LAM
    assert fingerprint['parent_checkpoint'] == 'output/academy/ledger/accepted.json'
    assert fingerprint['parent_ledger_sha256'] == ledger_sha
    assert fingerprint['trainer_sha256'] == trainer.file_sha256(Path(trainer.__file__))
    assert fingerprint['tokenizer_sha256'] == parent_state['tokenizer_sha256']
    assert fingerprint['optimizer'] == {'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0}
    assert fingerprint['random_labels'] is False
    assert seed in SEEDS


def child(out: str, seed: int) -> None:
    verify_fingerprint(seed)
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    parent_state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tokenizer = tokenizer_from_state(parent_state)
    records = trainer.build_training_records(parent_state, seed)
    model, index = trainer.train_auxiliary(
        records, tokenizer, parent_state, Path(out), seed=seed, steps=STEPS, lam=LAM)
    print(f'seed={seed} saved={out} windows={len(index)}')
    print(f'weights_sha256={weights_digest(model)}')


if __name__ == '__main__':
    child(sys.argv[1], int(sys.argv[2]))
