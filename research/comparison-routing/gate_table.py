"""Per-checkpoint gate table for the operation-routing lesson (read-only).

Applies the frozen gate of agents/tasks/ROUTING.md to every evaluation point
in the progress history, not only the selected candidate. The held-out group
metric needs the weights of each checkpoint, so it is reported only for the
selected candidate; every other part of the gate is exact per checkpoint.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as R
from mentra.evaluation.operations import qualifies
from mentra.training.trainer import _save_json

ROOT = Path(__file__).resolve().parent


def main():
    boundary = json.loads((R.OUT / 'baseline.json').read_text())['boundary']
    rows = []
    for seed_dir in sorted(R.OUT.glob('seed-*')):
        progress_path = seed_dir / 'progress.json'
        if not progress_path.exists():
            continue
        history = json.loads(progress_path.read_text())['history']
        for item in history:
            failing = []
            score = item['validation']
            if score['accuracy'] < .95:
                failing.append(f"routing.accuracy:{score['accuracy']:.4f}<0.9500")
            for label, counts in score.get('per_answer', {}).items():
                if counts.get('total') and counts['correct'] / counts['total'] < .95:
                    failing.append(f"routing.class:{label}:{counts['correct'] / counts['total']:.4f}<0.9500")
            retention = item['retention_validation']
            for name in R.PRIOR:
                if name not in boundary or name not in retention:
                    continue
                failing.extend(R.boundary_gate(name, boundary[name], retention[name]))
            for name in ('position1', 'position2', 'position3'):
                if name in retention and not qualifies(name, retention[name]):
                    failing.append(f'{name}:does_not_qualify')
            rows.append({'run': seed_dir.name, 'step': item['step'],
                         'routing_accuracy': score['accuracy'],
                         'selection_key': item['selection_key'],
                         'gate_passed_excluding_group_metric': not failing,
                         'failing': failing})
            print(json.dumps({'run': seed_dir.name, 'step': item['step'],
                              'routing': round(score['accuracy'], 4),
                              'passes_without_group_metric': not failing,
                              'failing': failing[:4]}), flush=True)
    summary = {}
    for run in sorted({row['run'] for row in rows}):
        run_rows = [row for row in rows if row['run'] == run]
        summary[run] = {
            'checkpoints': len(run_rows),
            'passing_excluding_group_metric': sum(1 for row in run_rows if row['gate_passed_excluding_group_metric']),
            'routing_at_or_above_0_95': sum(1 for row in run_rows if row['routing_accuracy'] >= .95),
        }
    _save_json({'rows': rows, 'summary': summary, 'confirmation_opened': False},
               ROOT / 'gate-table.json')
    print(json.dumps(summary))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
