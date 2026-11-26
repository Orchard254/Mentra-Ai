"""Run the pre-registered random-label control arm for auxiliary binding.

This is a research checkpoint runner only. It does not promote or change the
accepted student.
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


def main() -> None:
    print(f"parent_ledger_sha256={ledger_sha()}")
    print(f"seeds={SEEDS} steps={STEPS} lambda={LAM} random_labels=True")
    failures = []
    for seed in SEEDS:
        out = ROOT / f'output/auxiliary-binding-control-3seed/seed-{seed}'
        command = [PY, '-c', 'import sys; sys.path.insert(0, "scripts"); from scripts.run_auxiliary_control_3seed_child import child; child(sys.argv[1], int(sys.argv[2]))', str(out), str(seed)]
        print(f'\nRUN seed={seed} out={out}')
        result = subprocess.run(command, cwd=ROOT)
        print(f'exit={result.returncode}')
        if result.returncode != 0:
            failures.append(seed)
    print('\naccepted_sha256=' + ledger_sha())
    print('failures=' + (str(failures) if failures else '[]'))
    if failures:
        raise SystemExit(1)
    print('results: control candidates saved; no promotion')


if __name__ == '__main__':
    main()
