"""Compact evidence summary for every operation-routing run (read-only).

Reads the per-run reports under output/comparison-routing/ and writes a small
summary for the repository. The full per-step histories and the candidate
weights stay outside Git.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as R
from mentra.training.trainer import _save_json

ROOT = Path(__file__).resolve().parent


def collect():
    rows = []
    for entry in sorted(p for p in R.OUT.iterdir() if p.is_dir()):
        if entry.name.startswith('seed-'):
            variant, run_dirs = 'v1', [entry]
        else:
            variant = entry.name
            run_dirs = sorted(p for p in entry.glob('seed-*') if p.is_dir())
        for run_dir in run_dirs:
            report_path = run_dir / 'report.json'
            if not report_path.exists():
                continue
            report = json.loads(report_path.read_text())
            training = report.get('training', {})
            row = {'variant': variant, 'seed': report['seed'],
                   'passed': report['passed'], 'failing': report['failing'],
                   'routing_accuracy': report['routing_accuracy'],
                   'routing_group_accuracy': report['routing_group_accuracy'],
                   'routing_per_class': report['routing_per_class'],
                   'candidate_sha256': report.get('candidate_sha256'),
                   'selected_step': report.get('selected_step'),
                   'optimizer_steps_executed': training.get('optimizer_steps_executed'),
                   'new_example_presentations': training.get('new_example_presentations'),
                   'replay_example_presentations': training.get('replay_example_presentations'),
                   'answer_tokens_trained': training.get('answer_tokens_trained'),
                   'changed_parameter_tensors': training.get('changed_parameter_tensors'),
                   'seconds': training.get('seconds'),
                   'replay_slots': training.get('replay_slots'),
                   'replay_quota': training.get('replay_quota'),
                   'confirmation_opened': report.get('confirmation_opened')}
            verification = run_dir / 'verification.json'
            if verification.exists():
                verified = json.loads(verification.read_text())
                row['verified_passed'] = verified['passed']
                row['weight_fingerprint_match'] = verified['weight_fingerprint_match']
                row['verification_candidate_sha256'] = verified['candidate_sha256']
            rows.append(row)
    return rows


def main():
    rows = collect()
    summary = {}
    for variant in sorted({row['variant'] for row in rows}):
        variant_rows = [row for row in rows if row['variant'] == variant]
        summary[variant] = {
            'runs': len(variant_rows),
            'passed': sum(1 for row in variant_rows if row['passed']),
            'routing_at_or_above_0_95': sum(1 for row in variant_rows if row['routing_accuracy'] >= .95),
            'group_accuracy_at_or_above_0_95': sum(1 for row in variant_rows
                                                   if row['routing_group_accuracy'] >= .95),
            'total_seconds': round(sum(row.get('seconds') or 0 for row in variant_rows), 1),
            'total_steps': sum(row.get('optimizer_steps_executed') or 0 for row in variant_rows),
            'total_answer_tokens': sum(row.get('answer_tokens_trained') or 0 for row in variant_rows),
        }
    _save_json({'rows': rows, 'summary': summary, 'confirmation_opened': False},
               ROOT / 'summary.json')
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
