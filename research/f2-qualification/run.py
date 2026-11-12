"""F2 qualification experiment (N2): one accepted student, one copying rule.

    python research/f2-qualification/run.py [output_dir] [--parent PATH] [--max-steps N]

Protocol: ``agents/tasks/F2_COPYING.md``. The accepted F1 student
(``output/accepted/f1-code-seed-20261112.pt``, weights pinned in the
committed acceptance registry) continues onto the preregistered F2 lesson
under disclosed 12.5% replay (4 F1 teaching rows per 32-row batch, counted
exactly). Arms: 3x replay (primary), 3x no-replay (disclosed ablation,
reported, not gated), matched-budget scratch, accepted no-update, accepted
baseline. Checkpoint selection uses **public validation only**; the withheld
1600-item examination is answered once per arm, after training; the
F1-retention examination (1120 fresh items, seed 20261124, verified disjoint
from the F1 lesson and from the 20261115 frozen confirmation) is opened
exactly twice per arm (before and after). Weights stay outside Git; only
JSON evidence is committed.

No F2 acceptance is granted or implied by this script; acceptance requires
the separately frozen F2 confirmation, independent review and an owner
decision.
"""
import argparse
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import (atomic_torch_save, file_sha256, load_checkpoint,
                                          model_from_checkpoint, model_weight_sha256,
                                          training_state)
from mentra.data.codes import (categorize as f1_categorize,
                               make_code_confirmation, make_code_lesson,
                               validate_code_confirmation)
from mentra.data.copying import (LESSON_DATA_SEED as F2_DATA_SEED,
                                 LESSON_NAME as F2_LESSON_NAME,
                                 categorize as f2_categorize, copy_answer,
                                 make_copy_lesson, validate_copy_lesson)
from mentra.data.foundations import Row, digest
from mentra.evaluation.diagnosis import classify_failure
from mentra.evaluation.metrics import wilson_interval
from mentra.evaluation.operations import (category_gate, qualification_decision, qualifies,
                                          required_metric_values, score_operations)
from mentra.evaluation.readiness import constant_label_accuracy, readiness_verdict
from mentra.modeling.transformer import MentraLM
from mentra.training.academy import (StageOptions, train_stage, verified_accepted_parent)
from mentra.training.trainer import _save_json

REPO = Path(__file__).resolve().parents[2]
F1_LESSON_SEED = 20261112
F1_RETENTION_SEED = 20261124
F1_CONFIRMATION_SEED = 20261115
CONTINUATION_SEEDS = (20261131, 20261132, 20261133)
SCRATCH_SEED = 20261121
CONTROL_SEED = 20261131
REPLAY_PER_BATCH = 4  # of 32 = 12.5% F1 replay (preregistered)
MIN_ITEMS = 128
THRESHOLD = 0.95
HISTORICAL_SKILLS = ('engine', 'copy_symbol', 'copy_sequence', 'same')
ARMS = ([('accepted-f2-replay', seed) for seed in CONTINUATION_SEEDS]
        + [('accepted-f2-noreplay', seed) for seed in CONTINUATION_SEEDS]
        + [('scratch-f2', SCRATCH_SEED),
           ('accepted-no-update', CONTROL_SEED),
           ('accepted-baseline', CONTROL_SEED)])


def shaped_split(name, score):
    """Verdict-shaped split for the real failure-diagnosis classifier."""
    metrics = required_metric_values(name, score)
    failing = {key: value for key, value in metrics.items() if value < THRESHOLD}
    return {'accuracy': score['accuracy'], 'correct': score['correct'],
            'total': score['total'], 'terminated': score['terminated'],
            'termination_rate': score['termination_rate'],
            'qualifies': qualifies(name, score), 'failing_metrics': failing}


def echo_diagnostics(exam_rows):
    """Analytic first-symbol echo control: 0 exact match; 1/len byte accuracy."""
    if not exam_rows:
        raise ValueError('no examination rows')
    byte_accuracy = sum(1 / len(row.answer) for row in exam_rows) / len(exam_rows)
    return {'policy': 'always emit input[0] (1-byte prefix of the input)',
            'exact_match_accuracy': 0.0,
            'mean_byte_accuracy': round(byte_accuracy, 6),
            'note': 'analytic control computed from the examination answer key; no model'}


def retention_report(model, retention_exam, retention_categories):
    """Score the F1-retention exam once: overall, per category, Wilson 95% CIs."""
    overall = score_operations(model, retention_exam)
    categories = {}
    for name, rows in retention_categories.items():
        score = score_operations(model, list(rows))
        interval = wilson_interval(score['correct'], score['total'])
        categories[name] = {'correct': score['correct'], 'total': score['total'],
                            'accuracy': score['accuracy'],
                            'terminated': score['terminated'],
                            'termination_rate': score['termination_rate'],
                            'ci95': list(interval)}
    return {'overall_accuracy': overall['accuracy'],
            'overall_termination_rate': overall['termination_rate'],
            'overall_correct': overall['correct'], 'overall_total': overall['total'],
            'categories': categories}


def retention_passed(report):
    categories_ok = all(value['accuracy'] >= THRESHOLD for value in report['categories'].values())
    termination_ok = report['overall_termination_rate'] == 1.0 and all(
        value['termination_rate'] == 1.0 for value in report['categories'].values())
    return categories_ok and termination_ok


def run(root: Path, parent: Path, max_steps: int = 1200) -> dict:
    if root.exists() and any(root.iterdir()):
        raise ValueError('refusing to overwrite F2 qualification evidence')
    if not parent.is_file():
        raise ValueError(f'accepted F1 parent not found: {parent}')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    f2_lesson = make_copy_lesson(seed=F2_DATA_SEED)
    audit = validate_copy_lesson(f2_lesson)
    f2_categories = f2_categorize(f2_lesson.exam)
    f1_lesson = make_code_lesson(seed=F1_LESSON_SEED)
    f1_confirmation = make_code_confirmation(f1_lesson, seed=F1_CONFIRMATION_SEED)
    retention_exam = make_code_confirmation(f1_lesson, seed=F1_RETENTION_SEED,
                                            exclude=f1_confirmation)
    retention_audit = validate_code_confirmation(retention_exam, f1_lesson,
                                                 exclude=f1_confirmation)
    overlap = sorted({row.prompt for row in retention_exam}
                     & {row.prompt for row in f1_confirmation})
    if overlap:
        raise ValueError(f'retention examination overlaps the 20261115 frozen '
                         f'confirmation: {overlap[:3]}')
    retention_categories = f1_categorize(retention_exam)

    root.mkdir(parents=True, exist_ok=True)
    for label in ('train', 'validation', 'exam'):
        (root / f'{label}.jsonl').write_text(
            ''.join(json.dumps({'prompt': r.prompt, 'answer': r.answer}) + '\n'
                    for r in getattr(f2_lesson, label)), encoding='utf-8')
    (root / 'retention.jsonl').write_text(
        ''.join(json.dumps({'prompt': r.prompt, 'answer': r.answer}) + '\n'
                for r in retention_exam), encoding='utf-8')

    source = REPO / 'src' / 'mentra'
    protocol = {
        'task': 'f2-qualification',
        'contract': 'agents/tasks/F2_COPYING.md',
        'gate': ('F2 development qualification for the Academy learning contract; it '
                 'does not graduate a delivery-program gate and it never accepts a '
                 'checkpoint on its own.'),
        'data_seed': F2_DATA_SEED,
        'f1_lesson_seed': F1_LESSON_SEED,
        'f1_retention_seed': F1_RETENTION_SEED,
        'f1_confirmation_seed': F1_CONFIRMATION_SEED,
        'continuation_seeds': list(CONTINUATION_SEEDS),
        'scratch_seed': SCRATCH_SEED,
        'control_seed': CONTROL_SEED,
        'max_steps': max_steps,
        'batch_size': 32,
        'learning_rate': 0.001,
        'check_interval': 50,
        'replay': ('disclosed F1 replay on replay arms only: 4 of 32 rows per '
                   'optimizer batch (12.5%) drawn from the F1 teaching split, counted '
                   'exactly as replay_example_presentations/replay_answer_tokens in '
                   'the training record; selection, validation and examinations are '
                   'never mixed with replay rows'),
        'model': {'context_size': 32, 'd_model': 64, 'n_heads': 4, 'n_layers': 2},
        'accepted_parent': str(parent),
        'arms': [f'{arm}-seed-{seed}' for arm, seed in ARMS],
        'data_audit': audit,
        'f1_retention_exam': {'items': retention_audit['items'],
                              'sha256': retention_audit['sha256'],
                              'category_items': retention_audit['category_items'],
                              'disjoint_from_f1_lesson': True,
                              'disjoint_from_20261115_frozen_confirmation': True,
                              'openings_per_arm': 2},
        'torch': str(torch.__version__),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'threads': torch.get_num_threads(),
        'source_sha256': {str(path.relative_to(source)): file_sha256(path)
                          for path in sorted(source.rglob('*.py'))},
        'runner_sha256': file_sha256(Path(__file__)),
        'contract_sha256': file_sha256(REPO / 'agents' / 'tasks' / 'F2_COPYING.md'),
        'exam_policy': ('the student answers the withheld examination once per arm, '
                        'after training; the examination never informs selection or '
                        'thresholds; the constant-response control is computed '
                        'analytically from the answer key without any model'),
        'retention_policy': ('F1/CODE is the sole prior accepted skill (issue #80); '
                             'retention is measured on fresh seed-20261124 items '
                             'opened exactly twice per arm (before and after)'),
        'promotion': 'no curriculum credit beyond the measured F2 development verdict',
    }
    _save_json(protocol, root / 'protocol.json')

    baseline_constant = constant_label_accuracy(f2_lesson.exam)
    literal_a = sum(1 for row in f2_lesson.exam if row.answer == 'A') / len(f2_lesson.exam)
    echo = echo_diagnostics(f2_lesson.exam)
    config = StageOptions(seed=SCRATCH_SEED).model_config()
    results = []

    for arm, arm_seed in ARMS:
        is_candidate = arm in ('accepted-f2-replay', 'accepted-f2-noreplay')
        started = time.monotonic()
        ref_options = StageOptions(seed=arm_seed, max_steps=max_steps)

        # --- F1 retention, opening 1 of 2: before any F2 training ---
        if arm.startswith('accepted-'):
            pre_model, pre_fingerprint, parent_file_sha, foundation, entry = (
                verified_accepted_parent(parent, ref_options))
            pre_file_sha = parent_file_sha
            parent_id = entry['id']
        else:
            torch.manual_seed(arm_seed)
            pre_model = MentraLM(config)
            pre_fingerprint = model_weight_sha256(pre_model)
            pre_file_sha = None
            parent_id = None
        pre_retention = retention_report(pre_model, retention_exam, retention_categories)
        pre_fingerprint_before_del = pre_fingerprint
        if arm != 'accepted-baseline':
            del pre_model

        # --- Training (baseline does none) ---
        if arm == 'accepted-baseline':
            model = pre_model
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            taught = f2_lesson.train
            selected_validation = None
            training = {'mode': 'accepted_baseline_no_training',
                        'loop_iterations': 0, 'optimizer_steps_applied': 0,
                        'selected_step': 0,
                        'initial_weights_sha256': pre_fingerprint,
                        'final_weights_sha256': pre_fingerprint,
                        'parent_weights_sha256': pre_fingerprint,
                        'changed_parameter_tensors': 0,
                        'first_answer_loss': None, 'final_answer_loss': None,
                        'selected_answer_loss': None,
                        'selected_validation_loss': None,
                        'parent_checkpoint_sha256': pre_file_sha,
                        'parent_officially_accepted': True,
                        'accepted_parent_id': parent_id,
                        'accepted_parent_lesson': 'F1/CODE',
                        'answer_tokens_trained': 0, 'replay_enabled': False,
                        'replay_items_in_pool': 0, 'replay_per_batch': 0,
                        'replay_example_presentations': 0, 'replay_answer_tokens': 0,
                        'example_presentations': 0, 'teaching_examples_used': 0,
                        'history': [], 'seconds': 0.0}
        else:
            options = StageOptions(seed=arm_seed, max_steps=max_steps, batch_size=32,
                                   learning_rate=0.001, check_interval=50,
                                   mode=('no_update' if arm == 'accepted-no-update'
                                         else 'trained'))
            trained = train_stage(f2_lesson, options,
                                  parent=(parent if arm.startswith('accepted-') else None),
                                  replay=(f1_lesson.train if arm == 'accepted-f2-replay'
                                          else None),
                                  replay_per_batch=REPLAY_PER_BATCH)
            model, training, taught, optimizer = (trained.model, trained.training,
                                                  trained.taught, trained.optimizer)
            selected_validation = trained.selected_validation

        # --- F2 scoring after training ---
        oracle_rows = tuple(Row(row.prompt, copy_answer(row.prompt)) for row in taught)
        teaching = score_operations(model, taught)
        teaching_oracle = score_operations(model, oracle_rows)
        validation = score_operations(model, f2_lesson.validation)
        exam = score_operations(model, f2_lesson.exam)
        scores = {}
        for name, rows in f2_categories.items():
            score = score_operations(model, list(rows))
            scores[name] = {'correct': score['correct'], 'total': score['total'],
                            'accuracy': score['accuracy'],
                            'terminated': score['terminated'],
                            'termination_rate': score['termination_rate']}
        gate = category_gate({name: {'correct': v['correct'], 'total': v['total']}
                              for name, v in scores.items()},
                             threshold=THRESHOLD, min_items=MIN_ITEMS,
                             control={name: baseline_constant for name in scores},
                             require_control=True)
        exam_verdict = shaped_split(F2_LESSON_NAME, exam)
        teaching_verdict = shaped_split(F2_LESSON_NAME, teaching)
        verdict = readiness_verdict(training=training, teaching=teaching,
                                    teaching_oracle=teaching_oracle, exam=exam,
                                    baseline_accuracy=baseline_constant)
        # --- F1 retention, opening 2 of 2: after F2 training ---
        post_retention = retention_report(model, retention_exam, retention_categories)
        diagnosis = classify_failure(
            training_worked=training['optimizer_steps_applied'] > 0,
            taught=teaching_verdict, held_out=exam_verdict,
            accepted_skills=['F1/CODE'],
            retention_drops=[{'skill': 'F1/CODE',
                              'before': pre_retention['overall_accuracy'],
                              'after': post_retention['overall_accuracy'],
                              'established': True}],
            historical_skills=HISTORICAL_SKILLS,
            retention_measured=True,
            inventory_source='F1/CODE accepted in issue #80; the sole prior accepted skill')
        f1_retention_ok = retention_passed(post_retention)
        terminated = exam['terminated'] == exam['total']
        passed = (gate['passed'] and verdict['state'] == 'learned_mapping'
                  and verdict['fully_verified'] and terminated
                  and diagnosis['state'] == 'passed' and f1_retention_ok)
        wall_seconds = round(time.monotonic() - started, 3)

        checkpoint = training_state(
            model=model, optimizer=optimizer, step=training['optimizer_steps_applied'],
            data={'taught_sha256': digest(taught),
                  'validation_sha256': audit['validation_sha256'],
                  'exam_sha256': audit['exam_sha256'],
                  'retention_exam_sha256': retention_audit['sha256']},
            training=protocol, best_val_loss=training.get('selected_validation_loss'))
        checkpoint['foundation'] = {
            'lesson': F2_LESSON_NAME, 'arm': arm, 'student_seed': arm_seed,
            'development_pass': passed, 'officially_accepted': False,
            'initial_weights_sha256': training['initial_weights_sha256'],
            'final_weights_sha256': training['final_weights_sha256'],
            'parent_sha256': training.get('parent_checkpoint_sha256'),
            'accepted_parent_id': training.get('accepted_parent_id')}
        slug = ('replay' if arm == 'accepted-f2-replay' else
                'noreplay' if arm == 'accepted-f2-noreplay' else
                'scratch' if arm == 'scratch-f2' else
                'no-update' if arm == 'accepted-no-update' else 'baseline')
        name = (f'candidate-{slug}-seed-{arm_seed}.pt' if is_candidate
                else f'control-{slug}.pt')
        candidate_path = root / name
        record = {
            'arm': arm, 'student_seed': arm_seed, 'is_candidate': is_candidate,
            'options': (None if arm == 'accepted-baseline' else asdict(
                StageOptions(seed=arm_seed, max_steps=max_steps, batch_size=32,
                             learning_rate=0.001, check_interval=50,
                             mode=('no_update' if arm == 'accepted-no-update'
                                   else 'trained')))),
            'replay': {'enabled': training['replay_enabled'],
                       'per_batch': training['replay_per_batch'],
                       'presentations': training['replay_example_presentations'],
                       'answer_tokens': training['replay_answer_tokens']},
            'taught_sha256': digest(taught),
            'training': training,
            'wall_clock_seconds': wall_seconds,
            'pre_retention_fingerprint_matches': (
                training['initial_weights_sha256'] == pre_fingerprint_before_del),
            'retention_pre': pre_retention,
            'retention_post': post_retention,
            'retention_openings': 2,
            'f1_retention_passed': f1_retention_ok,
            'teaching_score': teaching,
            'teaching_oracle_score': teaching_oracle,
            'validation_score': validation,
            'selected_validation_score': selected_validation,
            'exam_score': exam,
            'exam_categories': scores,
            'category_gate': gate,
            'constant_label_baseline_accuracy': baseline_constant,
            'literal_constant_a_accuracy': literal_a,
            'first_symbol_echo_control': echo,
            'constant_controls': (
                "global: best single constant over the whole examination "
                f"({baseline_constant:.6f}); literal 'A' ({literal_a:.6f}) and the "
                "first-symbol echo reported as analytic diagnostics; per-category "
                "gate control is the global constant, exactly the F1 construction"),
            'readiness_verdict': verdict,
            'diagnosis': diagnosis,
            'exam_answers_terminated': terminated,
            'passed': passed,
        }
        record['candidate_sha256'] = atomic_torch_save(checkpoint, candidate_path)
        record['candidate_path'] = candidate_path.name
        record['candidate_size_bytes'] = os.path.getsize(candidate_path)
        saved = load_checkpoint(candidate_path)
        if saved['best_val_loss'] != training.get('selected_validation_loss'):
            raise RuntimeError('saved best_val_loss does not match the selected '
                               'validation loss')
        saved_model = model_from_checkpoint(saved, torch.device('cpu'))
        if model_weight_sha256(saved_model) != training['final_weights_sha256']:
            raise RuntimeError('saved checkpoint weights fingerprint does not match '
                               'the final training fingerprint')
        saved_model = None
        results.append(record)
        _save_json({'protocol': protocol, 'results': results, 'status': 'in_progress'},
                   root / 'results.json')
        print(json.dumps({'arm': arm, 'seed': arm_seed, 'passed': passed,
                          'verdict': verdict['state'], 'diagnosis': diagnosis['state'],
                          'exam_accuracy': exam['accuracy'],
                          'exam_termination': exam['termination_rate'],
                          'f1_retention_post': post_retention['overall_accuracy'],
                          'failed_categories': gate['failed_categories'],
                          'optimizer_steps': training['optimizer_steps_applied']}),
                      flush=True)

    replay_records = [r for r in results if r['arm'] == 'accepted-f2-replay']
    noreplay_records = [r for r in results if r['arm'] == 'accepted-f2-noreplay']
    gating_controls = [r for r in results
                       if r['arm'] in ('accepted-no-update', 'accepted-baseline')]
    scratch_records = [r for r in results if r['arm'] == 'scratch-f2']
    decision = qualification_decision([bool(r['passed']) for r in replay_records],
                                      [bool(r['passed']) for r in gating_controls],
                                      required=2)
    prior_f1 = None
    try:
        f1_results = json.loads((REPO / 'research' / 'f1-qualification' / 'evidence'
                                 / 'results.json').read_text(encoding='utf-8'))
        prior_f1 = f1_results.get('cost')
    except (OSError, json.JSONDecodeError) as error:
        prior_f1 = {'unavailable': str(error)}
    total_steps = sum(r['training']['optimizer_steps_applied'] for r in results)
    total_tokens = sum(r['training']['answer_tokens_trained'] for r in results)
    total_replay_tokens = sum(r['training']['replay_answer_tokens'] for r in results)
    total_seconds = sum(r['wall_clock_seconds'] for r in results)
    total_bytes = sum(r['candidate_size_bytes'] for r in results)
    report = {
        'protocol': protocol,
        'results': results,
        'status': 'complete',
        'qualified': decision['qualified'],
        'qualification_decision': decision,
        'qualification_rule': ('at least 2 of 3 replay-arm seeds pass every preregistered '
                               'condition and no gating control (accepted-no-update, '
                               'accepted-baseline) passes; the no-replay ablation and the '
                               'scratch control are reported, not gated'),
        'passing_replay_seeds': [r['student_seed'] for r in replay_records if r['passed']],
        'noreplay_results': [{'seed': r['student_seed'], 'passed': r['passed'],
                              'exam_accuracy': r['exam_score']['accuracy']}
                             for r in noreplay_records],
        'scratch_result': [{'seed': r['student_seed'], 'passed': r['passed'],
                            'exam_accuracy': r['exam_score']['accuracy']}
                           for r in scratch_records],
        'gating_controls_passed': [r['arm'] for r in gating_controls if r['passed']],
        'cost': {'optimizer_steps': total_steps, 'answer_tokens': total_tokens,
                 'replay_answer_tokens': total_replay_tokens,
                 'cpu_seconds': round(total_seconds, 3), 'gpu_seconds': 0,
                 'paid_services': 0,
                 'checkpoint_bytes_written': total_bytes,
                 'prior_f1_cost': prior_f1},
        'retention_policy': protocol['retention_policy'],
        'states': {f"{r['arm']}-{r['student_seed']}": r['readiness_verdict']['state']
                   for r in results},
    }
    _save_json(report, root / 'results.json')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', nargs='?', default='output/f2-qualification')
    parser.add_argument('--parent', default='output/accepted/f1-code-seed-20261112.pt',
                        help='accepted F1 parent artifact (registry-verified)')
    parser.add_argument('--max-steps', type=int, default=1200)
    arguments = parser.parse_args()
    summary = run(Path(arguments.output_dir), Path(arguments.parent),
                  max_steps=arguments.max_steps)
    print(json.dumps({'qualified': summary['qualified'],
                      'passing_replay_seeds': summary['passing_replay_seeds'],
                      'gating_controls_passed': summary['gating_controls_passed'],
                      'noreplay_results': summary['noreplay_results'],
                      'scratch_result': summary['scratch_result'],
                      'cost': summary['cost']}, indent=2))
