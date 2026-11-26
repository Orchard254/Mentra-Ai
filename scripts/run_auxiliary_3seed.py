"""Run the pre-registered 3-seed auxiliary binding objective.

This is a research checkpoint runner, not a promotion or canonical lesson change.
It writes one training fingerprint, trains three separate candidates, and reports
return codes without changing the accepted student.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
SEEDS = (27182, 314159, 271831)
LAM = 0.5
STEPS = 900


def ledger_sha() -> str:
    return hashlib.sha256((ROOT / 'output/academy/ledger/accepted.json').read_bytes()).hexdigest()


def write_training_fingerprint() -> Path:
    sys.path.insert(0, str(ROOT / 'scripts'))
    from mentra.artifacts.language import load
    import auxiliary_binding_trainer as trainer
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    parent_state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    by_seed = {}
    for seed in SEEDS:
        records = trainer.build_training_records(parent_state, seed)
        by_seed[str(seed)] = {
            'sha256': hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
            'count': len(records),
        }
    fingerprint = ROOT / 'output/auxiliary-binding-3seed/training-fingerprint.json'
    fingerprint.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema': 'auxiliary-binding-3seed-fingerprint-v1',
        'records_by_seed': by_seed,
        'seeds': list(SEEDS),
        'steps': STEPS,
        'lam': LAM,
        'parent_checkpoint': 'output/academy/ledger/accepted.json',
        'parent_ledger_sha256': ledger_sha(),
        'trainer_sha256': trainer.file_sha256(Path(trainer.__file__)),
        'tokenizer_sha256': parent_state['tokenizer_sha256'],
        'optimizer': {'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0},
        'random_labels': False,
    }
    fingerprint.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    return fingerprint


def main() -> None:
    fingerprint = write_training_fingerprint()
    print(f"parent_ledger_sha256={ledger_sha()}")
    print(f"fingerprint={fingerprint}")
    print(f"seeds={SEEDS} steps={STEPS} lambda={LAM}")
    failures = []
    for seed in SEEDS:
        out = ROOT / f'output/auxiliary-binding-3seed/seed-{seed}'
        command = [PY, '-c', 'import sys; sys.path.insert(0, "scripts"); from scripts.run_auxiliary_3seed_child import child; child(sys.argv[1], int(sys.argv[2]))', str(out), str(seed)]
        print(f'\nRUN seed={seed} out={out}')
        result = subprocess.run(command, cwd=ROOT)
        print(f'exit={result.returncode}')
        if result.returncode != 0:
            failures.append(seed)
    print('\naccepted_sha256=' + ledger_sha())
    print('failures=' + (str(failures) if failures else '[]'))
    if failures:
        raise SystemExit(1)
    print('results: candidates saved; no evaluation run, no promotion')


if __name__ == '__main__':
    main()
