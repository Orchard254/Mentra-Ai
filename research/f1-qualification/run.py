"""F1 qualification experiment: one student, one rule, three seeds, two controls.

    python research/f1-qualification/run.py [output_dir] [--max-steps N]

Protocol: `agents/tasks/F1_QUALIFICATION.md`. The withheld examination is
answered once per arm, after training, and never informs checkpoint selection
or a threshold. Weights are written outside Git; only the JSON evidence is
committed.

Arms:

* ``trained`` x 3 - the preregistered student seeds.
* ``untrained`` - the fresh initialization, scored on the same examination.
  A control, never a candidate.
* ``no_update`` - gradients computed, optimizer step never applied.
* ``shuffled_labels`` - the taught answers permuted. A control that shows the
  examination cannot be passed by memorising the teaching set.
"""
import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import (atomic_torch_save, file_sha256, load_checkpoint,
                                          model_from_checkpoint, model_weight_sha256,
                                          training_state)
from mentra.data.codes import (LESSON_NAME, categorize, code_answer,
                               make_code_lesson, validate_code_lesson)
from mentra.data.foundations import Row, digest
from mentra.evaluation.diagnosis import classify_failure
from mentra.evaluation.operations import category_gate, score_operations
from mentra.evaluation.operations import qualification_decision, qualifies, required_metric_values
from mentra.evaluation.readiness import constant_label_accuracy, readiness_verdict
from mentra.training.academy import StageOptions, train_stage
from mentra.training.trainer import _save_json

DATA_SEED = 20261112
STUDENT_SEEDS = (20261112, 20261113, 20261114)
CONTROL_SEED = 20261112
ARMS = ('trained', 'untrained', 'no_update', 'shuffled_labels')
MIN_ITEMS = 128
THRESHOLD = 0.95


def category_scores(model, categories) -> dict:
    """Correct and total counts per examination category."""
    scores = {}
    for name, rows in categories.items():
        score = score_operations(model, list(rows))
        scores[name] = {'correct': score['correct'], 'total': score['total'],
                        'accuracy': score['accuracy'],
                        'terminated': score['terminated'],
                        'termination_rate': score['termination_rate']}
    return scores


def shaped_split(name, score):
    """A `{'accuracy','qualifies','failing_metrics'}` verdict dict from a score.

    Both the readiness verdict and the failure classifier require a `qualifies`
    flag; the raw `score_operations` output does not carry one, so omitting it
    makes a perfect student look as though it never reproduced the lesson.
    """
    metrics = required_metric_values(name, score)
    failing = {key: value for key, value in metrics.items() if value < THRESHOLD}
    return {'accuracy': score['accuracy'], 'correct': score['correct'],
            'total': score['total'],
            'terminated': score['terminated'],
            'termination_rate': score['termination_rate'],
            'qualifies': qualifies(name, score),
            'failing_metrics': failing}


def run(root: Path, max_steps: int = 1200) -> dict:
    if root.exists() and any(root.iterdir()):
        raise ValueError('refusing to overwrite F1 qualification evidence')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    lesson = make_code_lesson(seed=DATA_SEED)
    audit = validate_code_lesson(lesson)
    categories = categorize(lesson.exam)
    root.mkdir(parents=True, exist_ok=True)
    for label in ('train', 'validation', 'exam'):
        rows = getattr(lesson, label)
        (root / f'{label}.jsonl').write_text(
            ''.join(json.dumps({'prompt': row.prompt, 'answer': row.answer}) + '\n'
                    for row in rows), encoding='utf-8')
    source = Path(__file__).resolve().parents[2] / 'src' / 'mentra'
    protocol = {
        'task': 'f1-qualification',
        'contract': 'agents/tasks/F1_QUALIFICATION.md',
        'gate': ('F1 qualification evidence for the Academy learning contract; it does '
                 'not graduate a delivery-program gate and it promotes nothing on its own.'),
        'data_seed': DATA_SEED,
        'student_seeds': list(STUDENT_SEEDS),
        'control_seed': CONTROL_SEED,
        'max_steps': max_steps,
        'batch_size': 32,
        'learning_rate': 0.001,
        'check_interval': 50,
        'model': {'context_size': 32, 'd_model': 64, 'n_heads': 4, 'n_layers': 2},
        'arms': list(ARMS),
        'data_audit': audit,
        'torch': str(torch.__version__),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'threads': torch.get_num_threads(),
        'source_sha256': {str(path.relative_to(source)): file_sha256(path)
                          for path in sorted(source.rglob('*.py'))},
        'runner_sha256': file_sha256(Path(__file__)),
        'contract_sha256': file_sha256(Path(__file__).resolve().parents[2]
                                       / 'agents' / 'tasks' / 'F1_QUALIFICATION.md'),
        'exam_policy': ('the student answers the withheld examination once per arm, after '
                        'training; the examination never informs selection or thresholds; '
                        'the constant-response control is computed analytically from the '
                        'answer key without any model'),
        'retention_policy': ('F1 is the first accepted student: the prior-skill inventory '
                              'is explicitly zero and the retention check is recorded with '
                              'that declaration'),
        'promotion': 'no curriculum credit beyond the measured F1 verdict',
    }
    _save_json(protocol, root / 'protocol.json')
    baseline = constant_label_accuracy(lesson.exam)
    results = []
    arms = [('trained', seed) for seed in STUDENT_SEEDS] + [
        ('untrained', CONTROL_SEED), ('no_update', CONTROL_SEED),
        ('shuffled_labels', CONTROL_SEED),
    ]
    for arm, arm_seed in arms:
        if True:
            options = StageOptions(seed=arm_seed, max_steps=max_steps, batch_size=32,
                                   learning_rate=0.001, check_interval=50, mode=arm)
            trained = train_stage(lesson, options)
            model = trained.model
            teaching = score_operations(model, trained.taught)
            oracle_rows = tuple(Row(row.prompt, code_answer(row.prompt))
                                 for row in trained.taught)
            teaching_oracle = score_operations(model, oracle_rows)
            validation = score_operations(model, lesson.validation)
            exam = score_operations(model, lesson.exam)
            teaching_verdict = shaped_split(LESSON_NAME, teaching)
            exam_verdict = shaped_split(LESSON_NAME, exam)
            verdict = readiness_verdict(
                training=trained.training, teaching=teaching,
                teaching_oracle=teaching_oracle, exam=exam,
                baseline_accuracy=baseline)
            diagnosis = classify_failure(
                training_worked=trained.training['optimizer_steps_applied'] > 0,
                taught=teaching_verdict, held_out=exam_verdict,
                accepted_skill_count=0, retention_drops=(),
                retention_measured=True,
                inventory_source='F1 is the first accepted student: explicit zero')
            scores = category_scores(model, categories)
            # The examination categories are overlapping slices of one
            # examination; the constant-response control is the F0 constant-label
            # control of the *whole examination* (the best single constant
            # answer across all 1120 items, 0.25), applied to every category.
            # A per-category control in a pure-class slice (e.g. code:Q, which
            # contains only Q) is 1.0 for any constant answer and is an
            # unbeatable bar; see the dated amendment in agents/tasks/F1_QUALIFICATION.md.
            gate = category_gate({name: {'correct': value['correct'], 'total': value['total']}
                                  for name, value in scores.items()},
                                 threshold=THRESHOLD, min_items=MIN_ITEMS,
                                 control={name: baseline for name in scores},
                                 require_control=True)
            terminated = exam['terminated'] == exam['total']
            passed = (gate['passed'] and verdict['state'] == 'learned_mapping'
                      and verdict['fully_verified'] and terminated
                      and diagnosis['state'] == 'passed')
            record = {
                'arm': arm,
                'student_seed': arm_seed,
                'is_candidate': arm == 'trained',
                'options': asdict(options),
                'taught_sha256': digest(trained.taught),
                'training': trained.training,
                'teaching_score': teaching,
                'teaching_oracle_score': teaching_oracle,
                'validation_score': validation,
                'selected_validation_score': trained.selected_validation,
                'exam_score': exam,
                'exam_categories': scores,
                'category_gate': gate,
                'constant_label_baseline_accuracy': baseline,
                'constant_label_control': ('global: the best single constant answer over '
                                           'the whole examination (the F0 control), applied '
                                           'to every category; see the dated amendment in '
                                           'agents/tasks/F1_QUALIFICATION.md'),
                'readiness_verdict': verdict,
                'diagnosis': diagnosis,
                'exam_answers_terminated': terminated,
                'passed': passed,
            }
            checkpoint = training_state(
                model=model, optimizer=trained.optimizer,
                step=trained.training['optimizer_steps_applied'],
                data={'taught_sha256': digest(trained.taught),
                      'validation_sha256': audit['validation_sha256'],
                      'exam_sha256': audit['exam_sha256']},
                training=protocol,
                best_val_loss=trained.training.get('selected_validation_loss'))
            checkpoint['foundation'] = {
                'lesson': LESSON_NAME,
                'arm': arm,
                'student_seed': arm_seed,
                'development_pass': passed,
                'officially_accepted': False,
                'initial_weights_sha256': trained.training['initial_weights_sha256'],
                'final_weights_sha256': trained.training['final_weights_sha256'],
                'parent_sha256': None,
            }
            candidate_path = (root /
                              (f'candidate-seed-{arm_seed}.pt' if arm == 'trained'
                               else f'control-{arm}.pt'))
            record['candidate_sha256'] = atomic_torch_save(checkpoint, candidate_path)
            record['candidate_path'] = candidate_path.name
            # Verify the saved field and the evidence agree: reload the file and
            # fail closed on any mismatch between the checkpoint's provenance
            # and this record.
            saved = load_checkpoint(candidate_path)
            expected_best = trained.training.get('selected_validation_loss')
            if saved['best_val_loss'] != expected_best:
                raise RuntimeError('saved best_val_loss does not match the selected '
                                   f'validation loss: {saved["best_val_loss"]} != {expected_best}')
            saved_model = model_from_checkpoint(saved, torch.device('cpu'))
            if model_weight_sha256(saved_model) != trained.training['final_weights_sha256']:
                raise RuntimeError('saved checkpoint weights fingerprint does not match '
                                   'the final training fingerprint')
            record['best_val_loss'] = saved['best_val_loss']
            results.append(record)
            _save_json({'protocol': protocol, 'results': results, 'status': 'in_progress'},
                       root / 'results.json')
            print(json.dumps({
                'arm': arm, 'seed': arm_seed, 'passed': passed,
                'readiness': verdict['state'], 'diagnosis': diagnosis['state'],
                'exam_accuracy': exam['accuracy'],
                'exam_termination': exam['termination_rate'],
                'failed_categories': gate['failed_categories'],
                'optimizer_steps': trained.training['optimizer_steps_applied'],
            }), flush=True)
    candidates = [record for record in results if record['is_candidate']]
    passing = [record for record in candidates if record['passed']]
    controls = [record for record in results if not record['is_candidate']]
    controls_passed = [record['arm'] for record in controls if record['passed']]
    decision = qualification_decision([record['passed'] for record in candidates],
                                      [record['passed'] for record in controls],
                                      required=2)
    qualified = decision['qualified']
    total_steps = sum(record['training']['optimizer_steps_applied'] for record in results)
    total_iterations = sum(record['training']['loop_iterations'] for record in results)
    total_tokens = sum(record['training']['answer_tokens_trained'] for record in results)
    total_seconds = sum(record['training']['seconds'] for record in results)
    report = {
        'protocol': protocol,
        'results': results,
        'status': 'complete',
        'qualified': qualified,
        'qualification_decision': decision,
        'qualification_rule': ('at least 2 of 3 trained seeds pass every preregistered '
                                'condition, and no control arm passes'),
        'passing_seeds': [record['student_seed'] for record in passing],
        'controls_passed': controls_passed,
        'cost': {'optimizer_steps': total_steps, 'loop_iterations': total_iterations,
                 'answer_tokens': total_tokens,
                 'cpu_seconds': round(total_seconds, 3), 'gpu_seconds': 0,
                 'paid_services': 0},
        'states': {f"{record['arm']}-{record['student_seed']}": record['readiness_verdict']['state']
                   for record in results},
    }
    _save_json(report, root / 'results.json')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', nargs='?', default='output/f1-qualification')
    parser.add_argument('--max-steps', type=int, default=1200)
    arguments = parser.parse_args()
    summary = run(Path(arguments.output_dir), max_steps=arguments.max_steps)
    print(json.dumps({'qualified': summary['qualified'],
                      'passing_seeds': summary['passing_seeds'],
                      'controls_passed': summary['controls_passed'],
                      'cost': summary['cost']}, indent=2))
