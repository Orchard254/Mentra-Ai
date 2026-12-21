"""Bounded word-formation lesson: 3 seeds x 2 arms, no promotion.

Preregistered in research/PRODUCTIVE_WORD_FORMATION_LESSON_PLAN.md. Runs the canonical
new-lesson continuation from the frozen accepted parent, evaluates sealed exams and prior
retention, and reports. No ledger write and no accepted-checkpoint change.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from mentra.artifacts.checkpoints import file_sha256
from mentra.curriculum.planner import accepted

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
SEEDS = (27182, 314159, 271831)
STEPS = 2800
OUT_BASE = ROOT / 'output/word-formation-v1'
LEDGER = ROOT / 'output/academy/ledger'


def run_one(seed: int, random_labels: bool, parent_checkpoint: Path) -> dict:
    arm = 'control' if random_labels else 'correct'
    out = OUT_BASE / arm / f'seed-{seed}'
    if (out / 'eval_results.json').exists():
        raise FileExistsError(f'refusing to overwrite evidence: {out}')
    command = [PY, str(ROOT / 'scripts/word_formation_lesson.py'),
               '--steps', str(STEPS), '--seed', str(seed),
               '--parent-checkpoint', str(parent_checkpoint),
               '--out-base', str(OUT_BASE / arm)]
    if random_labels:
        command.append('--random-labels')
    print(f'RUN seed={seed} arm={arm} out={out}', flush=True)
    result = subprocess.run(command, cwd=ROOT)
    print(f'exit={result.returncode}', flush=True)
    if result.returncode != 0:
        raise SystemExit(result.returncode)
    return json.loads((out / 'eval_results.json').read_text())


def main() -> None:
    ledger = accepted(LEDGER)
    parent_checkpoint = Path(ledger['checkpoint'])
    if not parent_checkpoint.is_absolute():
        parent_checkpoint = ROOT / parent_checkpoint
    if not parent_checkpoint.is_file():
        raise FileNotFoundError(f"accepted checkpoint is missing: {parent_checkpoint}")
    if file_sha256(parent_checkpoint) != ledger['checkpoint_sha256']:
        raise ValueError('accepted checkpoint file hash does not match the current ledger')
    results = {'correct': [], 'control': []}
    for random_labels, arm in ((False, 'correct'), (True, 'control')):
        for seed in SEEDS:
            results[arm].append(run_one(seed, random_labels, parent_checkpoint))
    controls = {r['seed']: r for r in results['control']}
    wins = sum(r['passed'] and r['scores']['sealed_comprehension']['acc'] >
               controls[r['seed']]['scores']['sealed_comprehension']['acc']
               for r in results['correct'])
    passes = sum(r['passed'] for r in results['correct'])
    print(json.dumps({'correct_seed_passes': passes, 'correct_beats_control_seeds': wins,
                      'correct_mean_held': round(sum(r['scores']['sealed_comprehension']['acc']
                                                    for r in results['correct']) / 3, 4),
                      'control_mean_held': round(sum(r['scores']['sealed_comprehension']['acc']
                                                    for r in results['control']) / 3, 4)},
                     sort_keys=True), flush=True)
    print(f'verdict={"PASS" if passes == 3 and wins >= 2 else "FAIL"}', flush=True)
    print('promotion=NOT_PERMITTED_no_ledger_write', flush=True)
    print('accepted_sha256=' + ledger['weights_sha256'], flush=True)


if __name__ == '__main__':
    main()
