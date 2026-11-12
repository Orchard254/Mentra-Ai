"""Compact per-arm evidence for the POS1 multi-seed comparison (read-only).

Loads each preserved arm candidate, re-applies the frozen per-metric boundary
gate from agents/tasks/REBUILD.md, and writes a small summary for the repo.
No training, no optimizer, no weights written. The full per-step arm reports
stay outside Git under output/comparison-rebuild/arm-*/.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as B
from mentra.artifacts.checkpoints import file_sha256, load_checkpoint, model_from_checkpoint
from mentra.training.lessons import weight_digest
from mentra.training.trainer import _save_json

ARMS = ('uniform16', 'targeted16')
SEEDS = (80, 81, 82)


def summarize(arm, seed, lessons, boundary):
    root = B.OUT / f'arm-{arm}-{seed}'
    candidate = root / 'position1-candidate.pt'
    if not candidate.exists():
        return None
    parent = load_checkpoint(B.fail_closed(candidate))
    model = model_from_checkpoint(parent, torch.device('cpu'))
    fingerprint = weight_digest(model)
    internal = parent['foundation']['final_weights_sha256']
    if fingerprint != internal:
        raise ValueError(f'{arm}-{seed}: internal weights fingerprint mismatch')
    target = 'position1'
    current = B.score_operations(model, lessons[target].validation)
    failed = []
    for name in B.ORDER:
        if name == target:
            continue
        score = B.score_operations(model, lessons[name].validation)
        if not B.boundary_gate(name, boundary[name], score):
            failed.append(name)
    return {'arm': arm, 'seed': seed,
            'new_skill_accuracy': current['accuracy'],
            'new_skill_qualifies': B.qualifies(target, current),
            'combined_gate_passed': B.stage_gate(target, current,
                                                 [lessons[n] for n in B.ORDER if n != target],
                                                 boundary,
                                                 {n: B.score_operations(model, lessons[n].validation)
                                                  for n in B.ORDER if n != target}),
            'failed_boundary_lessons': failed,
            'candidate_sha256': file_sha256(candidate),
            'final_weights_sha256': fingerprint,
            'weight_fingerprint_match': fingerprint == internal,
            'parent_sha256': parent['foundation']['parent_sha256'],
            'confirmation_opened': False}


def main():
    lessons = B.lessons()
    boundary = json.loads((B.OUT / 'baseline.json').read_text())['scores']
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            row = summarize(arm, seed, lessons, boundary)
            if row is None:
                continue
            rows.append(row)
            print(json.dumps({'arm': row['arm'], 'seed': row['seed'],
                              'new_skill': row['new_skill_accuracy'],
                              'combined_gate': row['combined_gate_passed'],
                              'failed': row['failed_boundary_lessons']}), flush=True)
    passed = sum(1 for r in rows if r['combined_gate_passed'])
    _save_json({'arms': rows, 'passed': passed, 'total': len(rows),
                'new_skill_at_or_above_0_95': sum(1 for r in rows if r['new_skill_accuracy'] >= .95),
                'confirmation_opened': False},
               Path(__file__).resolve().parent / 'arms-summary.json')
    print(json.dumps({'total': len(rows), 'combined_gate_passed': passed}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
