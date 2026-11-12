"""Learning-readiness experiment: one native student, one mapping, five arms.

    python research/learning-readiness/run.py [output_dir] [--max-steps N]

Protocol: `agents/tasks/READINESS.md`. The held-out examination is answered once
per arm, after training, and never informs checkpoint selection or a threshold.
Weights are written outside Git; only the JSON evidence is committed.
"""
import argparse
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import atomic_torch_save, file_sha256, training_state
from mentra.data.foundations import Row, digest
from mentra.data.readiness import make_readiness_lesson, readiness_oracle, validate_readiness_lesson
from mentra.evaluation.operations import score_operations
from mentra.evaluation.readiness import constant_label_accuracy, readiness_verdict
from mentra.training.readiness import (
    ReadinessOptions,
    readiness_validation_loss,
    train_readiness,
)
from mentra.training.trainer import _save_json

ARMS = ('trained', 'untrained', 'no_update', 'shuffled_labels', 'limited_teaching')
DATA_SEED = 1701
STUDENT_SEED = 42


def run(root: Path, max_steps: int = 400) -> dict:
    if root.exists() and any(root.iterdir()):
        raise ValueError('refusing to overwrite readiness evidence')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    lesson = make_readiness_lesson(seed=DATA_SEED)
    audit = validate_readiness_lesson(lesson)
    root.mkdir(parents=True, exist_ok=True)
    for label in ('train', 'validation', 'exam'):
        rows = getattr(lesson, label)
        (root / f'{label}.jsonl').write_text(
            ''.join(json.dumps({'prompt': row.prompt, 'answer': row.answer}) + '\n' for row in rows),
            encoding='utf-8')
    options = ReadinessOptions(seed=STUDENT_SEED, max_steps=max_steps, batch_size=32,
                               learning_rate=0.001, check_interval=50)
    source = Path(__file__).resolve().parents[2] / 'src' / 'mentra'
    protocol = {
        'task': 'learning-readiness',
        'contract': 'agents/tasks/READINESS.md',
        'gate': ('not a gate graduation; G01-style engineering evidence for a native '
                 'student learning a bounded lesson on unseen inputs, and a '
                 'prerequisite diagnostic for the relationship curriculum (G03). '
                 'G01 and G03 remain ungraduated.'),
        'data_seed': DATA_SEED,
        'student_seed': STUDENT_SEED,
        'options': asdict(options),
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
                                       / 'agents' / 'tasks' / 'READINESS.md'),
        'exam_policy': ('the model answers the held-out examination once per arm, after '
                        'training; the examination never informs selection or thresholds; '
                        'the constant-label control is computed analytically from the '
                        'exam answer key without any model'),
        'promotion': 'readiness diagnostic only; no curriculum credit',
    }
    _save_json(protocol, root / 'protocol.json')
    baseline = constant_label_accuracy(lesson.exam)
    results = []
    for arm in ARMS:
        arm_options = replace(options, mode=arm if arm != 'limited_teaching' else 'trained')
        arm_lesson = lesson
        if arm == 'limited_teaching':
            arm_lesson = replace(lesson, train=lesson.train[:4])
        trained = train_readiness(arm_lesson, arm_options)
        model = trained.model
        teaching = score_operations(model, trained.taught)
        oracle_rows = tuple(Row(row.prompt, readiness_oracle(row.prompt))
                            for row in trained.taught)
        teaching_oracle = score_operations(model, oracle_rows)
        validation = score_operations(model, lesson.validation)
        exam = score_operations(model, lesson.exam)
        public_loss = readiness_validation_loss(model, lesson.validation)
        verdict = readiness_verdict(training=trained.training, teaching=teaching,
                                    teaching_oracle=teaching_oracle, exam=exam,
                                    baseline_accuracy=baseline)
        state = training_state(model=model, optimizer=trained.optimizer,
                               step=trained.training['optimizer_steps_applied'],
                               data={'taught_sha256': digest(trained.taught),
                                     'validation_sha256': audit['validation_sha256'],
                                     'exam_sha256': audit['exam_sha256']},
                               training=protocol,
                               best_val_loss=public_loss)
        candidate = atomic_torch_save(state, root / f'{arm}-candidate.pt')
        record = {
            'arm': arm,
            'options': asdict(arm_options),
            'teaching_examples_used': trained.training['teaching_examples_used'],
            'taught_sha256': digest(trained.taught),
            'training': trained.training,
            'teaching_score': teaching,
            'teaching_oracle_score': teaching_oracle,
            'validation_score': validation,
            'public_validation_answer_loss': public_loss,
            'exam_score': exam,
            'constant_label_baseline_accuracy': baseline,
            'verdict': verdict,
            'candidate_sha256': candidate,
        }
        results.append(record)
        _save_json({'protocol': protocol, 'results': results, 'status': 'in_progress'},
                   root / 'results.json')
        print(json.dumps({'arm': arm, 'state': verdict['state'],
                          'teaching': teaching['accuracy'], 'exam': exam['accuracy'],
                          'exam_termination': exam['termination_rate'],
                          'optimizer_steps': trained.training['optimizer_steps_applied'],
                          'reasons': verdict['reasons']}), flush=True)
    total_steps = sum(record['training']['optimizer_steps_applied'] for record in results)
    total_iterations = sum(record['training']['loop_iterations'] for record in results)
    total_tokens = sum(record['training']['answer_tokens_trained'] for record in results)
    total_seconds = sum(record['training']['seconds'] for record in results)
    report = {
        'protocol': protocol,
        'results': results,
        'status': 'complete',
        'cost': {'optimizer_steps': total_steps, 'loop_iterations': total_iterations,
                 'answer_tokens': total_tokens,
                 'cpu_seconds': round(total_seconds, 3), 'gpu_seconds': 0,
                 'paid_services': 0},
        'states': {record['arm']: record['verdict']['state'] for record in results},
    }
    _save_json(report, root / 'results.json')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', nargs='?', default='output/learning-readiness')
    parser.add_argument('--max-steps', type=int, default=400)
    arguments = parser.parse_args()
    summary = run(Path(arguments.output_dir), max_steps=arguments.max_steps)
    print(json.dumps(summary['states'], indent=2))
