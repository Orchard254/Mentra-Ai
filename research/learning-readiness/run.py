"""Learning-readiness experiment: one native student, one mapping, five arms.

    python research/learning-readiness/run.py [output_dir]

Protocol: `agents/tasks/READINESS.md`. The held-out examination is opened once
per arm, after training, and never informs checkpoint selection. Weights are
written outside Git; only the JSON evidence is committed.
"""
import json
import platform
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import atomic_torch_save, file_sha256, training_state
from mentra.data.foundations import Row
from mentra.data.readiness import make_readiness_lesson, readiness_oracle, validate_readiness_lesson
from mentra.evaluation.operations import score_operations
from mentra.evaluation.readiness import constant_label_accuracy, readiness_verdict
from mentra.training.readiness import ReadinessOptions, train_readiness
from mentra.training.trainer import _save_json

ARMS = ('trained', 'untrained', 'no_update', 'shuffled_labels', 'limited_teaching')
DATA_SEED = 1701
STUDENT_SEED = 42


def run(root: Path) -> dict:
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
    options = ReadinessOptions(seed=STUDENT_SEED, max_steps=400, batch_size=32,
                               learning_rate=0.001, check_interval=50)
    source = Path(__file__).resolve().parents[2] / 'src' / 'mentra'
    protocol = {
        'task': 'learning-readiness',
        'contract': 'agents/tasks/READINESS.md',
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
        'exam_policy': 'opened once per arm after training; never used for selection',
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
        verdict = readiness_verdict(training=trained.training, teaching=teaching,
                                    teaching_oracle=teaching_oracle, exam=exam,
                                    baseline_accuracy=baseline)
        state = training_state(model=model, optimizer=trained.optimizer,
                               step=trained.training['steps_executed'],
                               data={'train_sha256': audit['train_sha256'],
                                     'validation_sha256': audit['validation_sha256'],
                                     'exam_sha256': audit['exam_sha256']},
                               training=protocol,
                               best_val_loss=trained.training['final_answer_loss'] or 0.0)
        candidate = atomic_torch_save(state, root / f'{arm}-candidate.pt')
        record = {
            'arm': arm,
            'options': asdict(arm_options),
            'teaching_examples_used': trained.training['teaching_examples_used'],
            'training': trained.training,
            'teaching_score': teaching,
            'teaching_oracle_score': teaching_oracle,
            'validation_score': validation,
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
                          'steps': trained.training['steps_executed'],
                          'reasons': verdict['reasons']}), flush=True)
    total_steps = sum(record['training']['steps_executed'] for record in results)
    total_tokens = sum(record['training']['answer_tokens_trained'] for record in results)
    total_seconds = sum(record['training']['seconds'] for record in results)
    report = {
        'protocol': protocol,
        'results': results,
        'status': 'complete',
        'cost': {'optimizer_steps': total_steps, 'answer_tokens': total_tokens,
                 'cpu_seconds': round(total_seconds, 3), 'gpu_seconds': 0,
                 'paid_services': 0},
        'states': {record['arm']: record['verdict']['state'] for record in results},
    }
    _save_json(report, root / 'results.json')
    return report


if __name__ == '__main__':
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('output/learning-readiness')
    summary = run(target)
    print(json.dumps(summary['states'], indent=2))
