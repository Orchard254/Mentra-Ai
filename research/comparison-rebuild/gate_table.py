"""Per-step gate table for the comparison rebuild (read-only, no training).

Applies the frozen combined gate from agents/tasks/REBUILD.md to EVERY
evaluation point recorded in the progress history, not only the selected
candidate, so the report can state whether any checkpoint of a stage would
have passed. Boundary = the position1-pass state (per-metric score dicts).
No weights are loaded or written.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as B
from mentra.training.trainer import _save_json

STAGES = ('position1', 'position2')


def gate_for_step(target, current, retention, boundary):
    """Return (passed, failing_lessons) for one candidate state."""
    failing = []
    if not B.qualifies(target, current):
        failing.append(f'{target}:new_skill')
    for name in B.ORDER:
        if name == target:
            continue
        score = retention.get(name)
        if score is None:
            continue
        if not B.boundary_gate(name, boundary[name], score):
            failing.append(name)
    return (not failing), failing


def stage_boundaries():
    """Boundary per stage, exactly as run.py advances it.

    Stage 1 boundary = the pre-rebuild baseline. After a stage passes, its
    own score becomes the boundary for the next stage (run.py:
    boundary[target] = result['validation']).
    """
    base = json.loads((B.OUT / 'baseline.json').read_text())['scores']
    boundaries = {'position1': dict(base)}
    history = json.loads((Path(__file__).resolve().parent
                          / 'position1-progress.json').read_text())['history']
    passing = [h for h in history if h['selection_key'][0] > 0
               and B.qualifies('position1', h['validation'])]
    if not passing:
        raise ValueError('position1 stage has no qualifying evaluation point')
    best = max(passing, key=lambda h: tuple(h['selection_key']))
    boundary = dict(base)
    boundary['position1'] = best['validation']
    boundaries['position2'] = boundary
    return boundaries, best['step']


def main():
    boundaries, position1_pass_step = stage_boundaries()
    table = []
    for stage in STAGES:
        boundary = boundaries[stage]
        history = json.loads((Path(__file__).resolve().parent
                              / f'{stage}-progress.json').read_text())['history']
        for item in history:
            passed, failing = gate_for_step(stage, item['validation'],
                                            item['retention_validation'], boundary)
            table.append({'stage': stage, 'step': item['step'],
                          'new_skill_accuracy': item['validation']['accuracy'],
                          'selection_key': item['selection_key'],
                          'combined_gate_passed': passed,
                          'failing': failing})
            print(json.dumps({'stage': stage, 'step': item['step'],
                              'new_skill': item['validation']['accuracy'],
                              'gate': passed, 'failing': failing}), flush=True)
    summary = {'position1_boundary_step': position1_pass_step}
    for stage in STAGES:
        rows = [r for r in table if r['stage'] == stage]
        summary[stage] = {
            'evaluation_points': len(rows),
            'points_passing_combined_gate': sum(1 for r in rows if r['combined_gate_passed']),
            'new_skill_at_or_above_0_95': sum(1 for r in rows if r['new_skill_accuracy'] >= .95),
        }
    _save_json({'rows': table, 'summary': summary, 'confirmation_opened': False},
               Path(__file__).resolve().parent / 'gate-table.json')
    print(json.dumps(summary))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
