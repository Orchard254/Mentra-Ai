"""Pilot for the preregistered contrastive binding lesson (1 seed x 2 arms).

Research only: writes matched arm fingerprints, trains two candidates from the frozen
accepted parent, scores them with the unchanged fixed-gate evaluator, and reports.
No promotion, no canonical ledger write.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
import auxiliary_binding_trainer as trainer
import contrastive_binding_trainer as ct
import evaluate_auxiliary_candidates as evaluator

SEED = 27182
STEPS = 300
LAM = 0.5
OUT = ROOT / 'output/contrastive-binding-pilot'


def ledger_sha() -> str:
    return hashlib.sha256((ROOT / 'output/academy/ledger/accepted.json').read_bytes()).hexdigest()


def write_fingerprint(parent_state: dict, random_labels: bool) -> Path:
    records = trainer.build_training_records(parent_state, SEED)
    payload = {
        'schema': 'contrastive-pilot-fingerprint-v1',
        'records_by_seed': {str(SEED): {
            'sha256': hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
            'count': len(records),
        }},
        'seeds': [SEED],
        'steps': STEPS,
        'lam': LAM,
        'margin': ct.MARGIN,
        'parent_checkpoint': 'output/academy/ledger/accepted.json',
        'parent_ledger_sha256': ledger_sha(),
        'trainer_sha256': ct.file_sha256(Path(ct.__file__)),
        'tokenizer_sha256': parent_state['tokenizer_sha256'],
        'optimizer': {'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0},
        'random_labels': random_labels,
    }
    arm = 'control' if random_labels else 'correct'
    path = OUT / arm / 'training-fingerprint.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    return path


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    parent_state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tokenizer = tokenizer_from_state(parent_state)
    trainer.verify_vocabulary_isolation()

    correct_fp = write_fingerprint(parent_state, False)
    control_fp = write_fingerprint(parent_state, True)
    print(f'fingerprint_correct={correct_fp}')
    print(f'fingerprint_control={control_fp}')
    print(f'seeds=[{SEED}] steps={STEPS} lambda={LAM} margin={ct.MARGIN}')

    results = {}
    for random_labels, arm in ((False, 'correct'), (True, 'control')):
        records = trainer.build_training_records(parent_state, SEED)
        out = OUT / arm / f'seed-{SEED}'
        _model, pairs = ct.train_contrastive(
            records, tokenizer, parent_state, out, seed=SEED, steps=STEPS,
            lam=LAM, random_labels=random_labels)
        fingerprint = json.loads((OUT / arm / 'training-fingerprint.json').read_text())
        results[arm] = evaluator.audit_seed(out, SEED, arm, fingerprint)
        print(json.dumps(results[arm], sort_keys=True))
        print(f'arm={arm} contrastive_pairs={pairs}')

    print(json.dumps(evaluator.verify_arm_provenance(OUT / 'correct', OUT / 'control'),
                     sort_keys=True))
    adjudication = evaluator.compare_arms([results['correct']], [results['control']])
    print(json.dumps(adjudication, sort_keys=True))
    print('promotion=NOT_PERMITTED_PILOT_no_full_3seed_grid')
    print('accepted_sha256=' + trainer.file_sha256(trainer.LEDGER))


if __name__ == '__main__':
    main()
