"""Independent lineage and gate-evidence verifier for the F1 candidates.

Read-only. Given a directory of stage-run checkpoints and the run's
``results.json`` evidence (default: the committed evidence), it re-derives
every claim the review needs:

* the file on disk hashes to the digest recorded in the evidence;
* the checkpoint loads under the strict schema, its config matches the
  preregistered model config, and ``officially_accepted`` is false;
* the recomputed weight fingerprint matches both the checkpoint's
  ``foundation.final_weights_sha256`` and the evidence record;
* the initial weights reproduce the fresh initialization of the recorded
  student seed (same model code, same seed);
* the recorded data digests match the committed lesson data digests;
* the saved ``best_val_loss`` equals the recorded selected validation loss,
  which equals the recorded history at the selected step;
* the parent chain is exactly ``None`` (first accepted student lineage).

    python research/f1-qualification/lineage_check.py [run_dir] [evidence_results.json]

Exits non-zero on any mismatch.
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import (file_sha256, load_checkpoint,
                                          model_from_checkpoint, model_weight_sha256)
from mentra.data.codes import make_code_lesson, validate_code_lesson
from mentra.modeling.transformer import MentraLM, ModelConfig

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RUN = REPO / 'output' / 'f1-qualification'
DEFAULT_EVIDENCE = REPO / 'research' / 'f1-qualification' / 'evidence' / 'results.json'
EXPECTED_CONFIG = asdict(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
UPDATING_ARMS = ('trained', 'shuffled_labels')


def _fresh_init_digest(seed: int) -> str:
    """Re-derive the initial weight fingerprint the way train_stage does."""
    torch.manual_seed(seed)
    model = MentraLM(ModelConfig(**EXPECTED_CONFIG))
    return model_weight_sha256(model)


def verify(run_dir: Path, evidence_path: Path) -> dict:
    evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
    lesson = make_code_lesson(seed=evidence['protocol']['data_seed'])
    audit = validate_code_lesson(lesson)
    checks = []
    failures = []

    def record(name, ok, detail=''):
        checks.append({'check': name, 'passed': bool(ok), 'detail': detail})
        if not ok:
            failures.append(name)

    record('evidence_status_complete', evidence.get('status') == 'complete')
    record('qualification_decision_recorded', isinstance(evidence.get('qualification_decision'), dict))
    record('controls_none_passed', evidence.get('controls_passed') == [])

    for record_ in evidence['results']:
        arm = record_['arm']
        seed = record_['student_seed']
        name = f'{arm}-{seed}'
        checkpoint_path = run_dir / record_['candidate_path']
        record(f'{name}:file_present', checkpoint_path.is_file(), str(checkpoint_path))
        if not checkpoint_path.is_file():
            continue
        file_digest = file_sha256(checkpoint_path)
        record(f'{name}:file_sha256', file_digest == record_['candidate_sha256'],
               f'{file_digest} vs {record_["candidate_sha256"]}')
        checkpoint = load_checkpoint(checkpoint_path)
        config = dict(checkpoint['config'])
        record(f'{name}:config_matches_preregistration', config == EXPECTED_CONFIG,
               str(config))
        foundation = checkpoint.get('foundation') or {}
        record(f'{name}:officially_accepted_false',
               foundation.get('officially_accepted') is False)
        record(f'{name}:is_candidate_flag',
               record_['is_candidate'] == (arm == 'trained'))
        record(f'{name}:step_matches_optimizer_steps',
               checkpoint['step'] == record_['training']['optimizer_steps_applied'],
               f"{checkpoint['step']} vs {record_['training']['optimizer_steps_applied']}")
        data = checkpoint['data']
        record(f'{name}:taught_digest_matches_lesson',
               data.get('taught_sha256') == record_['taught_sha256'])
        record(f'{name}:validation_digest_matches_lesson',
               data.get('validation_sha256') == audit['validation_sha256'])
        record(f'{name}:exam_digest_matches_lesson',
               data.get('exam_sha256') == audit['exam_sha256'])
        model = model_from_checkpoint(checkpoint, torch.device('cpu'))
        fingerprint = model_weight_sha256(model)
        record(f'{name}:weights_fingerprint_matches_checkpoint',
               fingerprint == foundation.get('final_weights_sha256'),
               f'{fingerprint[:16]}... vs {str(foundation.get("final_weights_sha256"))[:16]}...')
        record(f'{name}:weights_fingerprint_matches_evidence',
               fingerprint == record_['training']['final_weights_sha256'])
        record(f'{name}:initial_weights_match_fresh_seed_init',
               record_['training']['initial_weights_sha256'] == _fresh_init_digest(seed),
               f'seed {seed}')
        selected = record_['training'].get('selected_step', 0)
        best = record_.get('best_val_loss')
        history = {row['step']: row for row in record_['training']['history']}
        expected_best = (None if selected == 0 else history[selected]['public_validation_loss'])
        record(f'{name}:best_val_loss_saved_matches_history',
               best == expected_best, f'saved {best} vs history {expected_best}')
        if checkpoint['best_val_loss'] is not None:
            record(f'{name}:checkpoint_best_val_loss_matches_evidence',
                   checkpoint['best_val_loss'] == best)
        record(f'{name}:parent_is_none_first_lineage',
               foundation.get('parent_sha256') is None)
        record(f'{name}:parent_checkpoint_sha256_recorded',
               record_['training'].get('parent_checkpoint_sha256') is None)
        if arm in UPDATING_ARMS:
            record(f'{name}:final_differs_from_initial',
                   record_['training']['final_weights_sha256'] !=
                   record_['training']['initial_weights_sha256'])
            record(f'{name}:weight_tensors_changed',
                   record_['training']['changed_parameter_tensors'] > 0)
        else:
            record(f'{name}:weights_unchanged_in_control',
                   record_['training']['final_weights_sha256'] ==
                   record_['training']['initial_weights_sha256']
                   and record_['training']['changed_parameter_tensors'] == 0)

    passed = all(check['passed'] for check in checks)
    return {'run_dir': str(run_dir), 'evidence': str(evidence_path),
            'passed': passed, 'failure_count': len(failures),
            'failures': failures, 'checks': checks}


def main() -> int:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN
    evidence = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_EVIDENCE
    report = verify(run_dir, evidence)
    print(json.dumps({'passed': report['passed'], 'failure_count': report['failure_count'],
                      'failures': report['failures'],
                      'checks': len(report['checks'])}, indent=2))
    if not report['passed']:
        for check in report['checks']:
            if not check['passed']:
                print(json.dumps(check))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
