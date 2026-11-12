"""Frozen independent confirmation examination for the F1 candidates.

This is the separate, frozen, independent confirmation required before any
official F1 acceptance decision. The development examination (1120 items,
already opened once per arm) cannot serve as its own confirmation. This
examination uses a fresh data seed, 1120 fresh items, disjoint from every
prompt the candidates and their gate were exposed to, verified by the oracle,
and frozen (with digests) **before** any candidate is scored on it.

Step 1 (freeze):     python research/f1-confirmation/confirm.py --freeze
Step 2 (score):      python research/f1-confirmation/confirm.py --score [run_dir]
    exits 0 when at least 2 of 3 trained candidates pass every preregistered
    condition and no control passes; exits 3 otherwise (fail closed);
    exits 2 on protocol drift.

No candidate is retrained, reselected or re-parameterised for this step; the
weights scored here are byte-identical to the development candidates. A
candidate whose digest does not match the development evidence **fails
closed** (it cannot pass, whatever its scores). Only JSON evidence is
committed; checkpoints stay outside Git.

Note: because the source hash of this runner is frozen into the protocol,
changing this file invalidates a previously frozen protocol for re-scoring;
the next confirmation workflow must freeze a new protocol.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import (file_sha256, load_checkpoint,
                                          model_from_checkpoint)
from mentra.data.codes import (CONFIRMATION_DATA_SEED, LESSON_NAME,
                                categorize, code_answer, make_code_confirmation,
                                make_code_lesson, validate_code_confirmation,
                                validate_code_lesson)
from mentra.data.foundations import Row
from mentra.evaluation.diagnosis import classify_failure
from mentra.evaluation.operations import (category_gate, qualification_decision,
                                          qualifies, required_metric_values,
                                          score_operations)
from mentra.evaluation.readiness import constant_label_accuracy, readiness_verdict

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = REPO / 'research' / 'f1-confirmation' / 'evidence'
PROTOCOL_PATH = EVIDENCE / 'protocol.json'
RESULTS_PATH = EVIDENCE / 'results.json'
DEVELOPMENT_EVIDENCE = (REPO / 'research' / 'f1-qualification'
                        / 'evidence' / 'results.json')
THRESHOLD = 0.95
MIN_ITEMS = 128
STUDENT_SEEDS = (20261112, 20261113, 20261114)
CONTROL_SEED = 20261112


def shaped_split(name, score):
    metrics = required_metric_values(name, score)
    failing = {key: value for key, value in metrics.items() if value < THRESHOLD}
    return {'accuracy': score['accuracy'], 'correct': score['correct'],
            'total': score['total'],
            'terminated': score['terminated'],
            'termination_rate': score['termination_rate'],
            'qualifies': qualifies(name, score),
            'failing_metrics': failing}


def confirmation_candidate_pass(*, gate_passed, learned_mapping, fully_verified,
                                terminated, diagnosis_passed,
                                matches_development_candidate):
    """Fail-closed acceptance predicate for the frozen confirmation.

    Every argument must be true. A candidate that is not byte-identical to
    the development evidence (different weights, different bytes) is, by
    construction, an unauthorised re-parameterisation for this examination
    and must not pass, no matter how well it scored.
    """
    return bool(gate_passed and learned_mapping and fully_verified and terminated
                and diagnosis_passed and matches_development_candidate)


def build():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    lesson = make_code_lesson(seed=20261112)
    confirmation = make_code_confirmation(lesson, seed=CONFIRMATION_DATA_SEED)
    audit = validate_code_confirmation(confirmation, lesson)
    return lesson, confirmation, audit


def source_hashes():
    source = REPO / 'src' / 'mentra'
    return {str(path.relative_to(source)): file_sha256(path)
            for path in sorted(source.rglob('*.py'))}


def freeze():
    lesson, confirmation, audit = build()
    protocol = {
        'task': 'f1-independent-confirmation',
        'contract': 'agents/tasks/F1_QUALIFICATION.md',
        'gate': ('Frozen independent confirmation required before any official F1 '
                 'acceptance decision; not a delivery-program gate and not a '
                 'promotion on its own.'),
        'data_seed': 20261112,
        'confirmation_seed': CONFIRMATION_DATA_SEED,
        'lesson_audit': validate_code_lesson(lesson),
        'confirmation_audit': audit,
        'development_evidence': 'research/f1-qualification/evidence/results.json',
        'development_runner_sha256': file_sha256(
            REPO / 'research' / 'f1-qualification' / 'run.py'),
        'confirmation_runner_sha256': file_sha256(Path(__file__)),
        'source_sha256': source_hashes(),
        'torch': str(torch.__version__),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'items_policy': ('fresh operands, verified disjoint from every teaching, '
                         'validation and examination prompt of the development '
                         'lesson; labels recomputed by the oracle; generated once '
                         'before any candidate is scored on them'),
        'scoring_policy': ('candidates are scored exactly once here; no selection, '
                           'retraining, re-parameterisation or threshold setting '
                           'involves this examination'),
        'promotion': 'no curriculum credit beyond the measured F1 verdict',
        'officially_accepted': False,
    }
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    if PROTOCOL_PATH.exists():
        raise SystemExit(f'refusing to overwrite the frozen protocol: {PROTOCOL_PATH}')
    PROTOCOL_PATH.write_text(json.dumps(protocol, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'frozen': str(PROTOCOL_PATH),
                      'confirmation_items': audit['items'],
                      'confirmation_sha256': audit['sha256'],
                      'category_items': audit['category_items']}, indent=2))
    return 0


def check_frozen():
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding='utf-8'))
    if protocol.get('confirmation_runner_sha256') != file_sha256(Path(__file__)):
        raise RuntimeError('confirmation runner changed since the protocol was frozen')
    lesson, confirmation, audit = build()
    if audit['sha256'] != protocol['confirmation_audit']['sha256']:
        raise RuntimeError('confirmation items changed since the protocol was frozen')
    if source_hashes() != protocol['source_sha256']:
        raise RuntimeError('product source changed since the protocol was frozen')
    if validate_code_lesson(lesson)['exam_sha256'] != protocol['lesson_audit']['exam_sha256']:
        raise RuntimeError('the development lesson changed since the protocol was frozen')
    return protocol, lesson, confirmation, audit


def score(run_dir: Path):
    if not PROTOCOL_PATH.exists():
        raise RuntimeError('the confirmation protocol is not frozen yet; run --freeze first')
    protocol, lesson, confirmation, audit = check_frozen()
    started = time.monotonic()
    baseline = constant_label_accuracy(confirmation)
    development = json.loads(DEVELOPMENT_EVIDENCE.read_text(encoding='utf-8'))
    dev_by_path = {record['candidate_path']: record for record in development['results']}
    arms = [('trained', seed) for seed in STUDENT_SEEDS] + [
        ('untrained', CONTROL_SEED), ('no_update', CONTROL_SEED),
        ('shuffled_labels', CONTROL_SEED),
    ]
    results = []
    for arm, seed in arms:
        candidate_name = (f'candidate-seed-{seed}.pt' if arm == 'trained'
                          else f'control-{arm}.pt')
        checkpoint_path = run_dir / candidate_name
        record = {'arm': arm, 'student_seed': seed,
                  'is_candidate': arm == 'trained',
                  'officially_accepted': False}
        if not checkpoint_path.is_file():
            record['error'] = f'missing checkpoint: {checkpoint_path}'
            results.append(record)
            continue
        file_digest = file_sha256(checkpoint_path)
        checkpoint = load_checkpoint(checkpoint_path)
        foundation = checkpoint.get('foundation') or {}
        if foundation.get('officially_accepted') is not False:
            raise RuntimeError(f'{candidate_name} does not record officially_accepted=false')
        dev_record = dev_by_path.get(candidate_name)
        record['candidate_sha256'] = file_digest
        record['development_candidate_sha256'] = (dev_record or {}).get('candidate_sha256')
        record['matches_development_candidate'] = (
            dev_record is not None and dev_record['candidate_sha256'] == file_digest)

        model = model_from_checkpoint(checkpoint, torch.device('cpu'))
        teaching = score_operations(model, lesson.train)
        oracle_rows = tuple(Row(row.prompt, code_answer(row.prompt))
                            for row in lesson.train)
        oracle = score_operations(model, oracle_rows)
        validation = score_operations(model, lesson.validation)
        confirmation_score = score_operations(model, confirmation)
        confirmation_verdict = shaped_split(LESSON_NAME, confirmation_score)
        teaching_verdict = shaped_split(LESSON_NAME, teaching)
        dev_training = (dev_record or {}).get('training', {})
        verdict = readiness_verdict(
            training=dev_training, teaching=teaching,
            teaching_oracle=oracle, exam=confirmation_score,
            baseline_accuracy=baseline)
        diagnosis = classify_failure(
            training_worked=dev_training.get('optimizer_steps_applied', 0) > 0,
            taught=teaching_verdict, held_out=confirmation_verdict,
            accepted_skill_count=0, retention_drops=(),
            retention_measured=True,
            inventory_source='F1 is the first accepted student: explicit zero')
        categories = categorize(confirmation)
        gate_input = {}
        for name, rows in categories.items():
            score = score_operations(model, list(rows))
            gate_input[name] = {'correct': score['correct'], 'total': score['total'],
                                'accuracy': score['accuracy'],
                                'terminated': score['terminated'],
                                'termination_rate': score['termination_rate']}
        gate = category_gate({name: {'correct': value['correct'], 'total': value['total']}
                              for name, value in gate_input.items()},
                             threshold=THRESHOLD, min_items=MIN_ITEMS,
                             control={name: baseline for name in gate_input},
                             require_control=True)
        terminated = confirmation_score['terminated'] == confirmation_score['total']
        candidate_pass = confirmation_candidate_pass(
            gate_passed=gate['passed'],
            learned_mapping=verdict['state'] == 'learned_mapping',
            fully_verified=verdict['fully_verified'],
            terminated=terminated,
            diagnosis_passed=diagnosis['state'] == 'passed',
            matches_development_candidate=record['matches_development_candidate'])
        record.update({
            'teaching_score': teaching,
            'teaching_oracle_score': oracle,
            'validation_score': validation,
            'confirmation_score': confirmation_score,
            'confirmation_categories': gate_input,
            'category_gate': gate,
            'constant_label_baseline_accuracy': baseline,
            'readiness_verdict': verdict,
            'diagnosis': diagnosis,
            'confirmation_answers_terminated': terminated,
            'passed': candidate_pass,
        })
        results.append(record)
        print(json.dumps({'arm': arm, 'seed': seed, 'passed': candidate_pass,
                          'confirmation_accuracy': confirmation_score['accuracy'],
                          'termination': confirmation_score['termination_rate'],
                          'verdict': verdict['state'],
                          'diagnosis': diagnosis['state'],
                          'failed_categories': gate['failed_categories'],
                          'matches_development_candidate': record['matches_development_candidate']}),
                      flush=True)
    candidates = [record for record in results if record['is_candidate']]
    passing = [record for record in candidates if record.get('passed')]
    controls = [record for record in results if not record['is_candidate']]
    decision = qualification_decision([bool(record.get('passed')) for record in candidates],
                                      [bool(record.get('passed')) for record in controls],
                                      required=2)
    seconds = round(time.monotonic() - started, 3)
    report = {
        'protocol': protocol,
        'results': results,
        'status': 'complete',
        'confirmation_exam_policy': protocol['scoring_policy'],
        'officially_accepted': False,
        'qualified': decision['qualified'],
        'qualification_decision': decision,
        'passing_seeds': [record['student_seed'] for record in passing],
        'controls_passed': [record['arm'] for record in controls if record.get('passed')],
        'cost': {'optimizer_steps': 0, 'gpu_seconds': 0, 'paid_services': 0,
                 'scoring_cpu_seconds': seconds},
        'note': ('no candidate was trained, retrained, reselected, retuned or '
                 're-parameterised for this examination; weights are the '
                 'development candidates, byte-verified against the development '
                 'evidence'),
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'qualified': decision['qualified'],
                      'passing_seeds': report['passing_seeds'],
                      'controls_passed': report['controls_passed'],
                      'scoring_cpu_seconds': seconds}, indent=2))
    return 0 if decision['qualified'] else 3


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', action='store_true',
                        help='freeze the confirmation protocol (step 1)')
    parser.add_argument('--score', action='store_true',
                        help='score the development candidates once (step 2)')
    parser.add_argument('run_dir', nargs='?',
                        default=str(REPO / 'output' / 'f1-qualification'),
                        help='directory holding candidate-seed-*.pt and control-*.pt')
    arguments = parser.parse_args()
    if arguments.freeze:
        raise SystemExit(freeze())
    if arguments.score:
        raise SystemExit(score(Path(arguments.run_dir)))
    parser.error('choose --freeze or --score')
