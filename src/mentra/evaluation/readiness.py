"""Readiness verdicts: separate failed training, memorization and rule learning.

A readiness run has to be classifiable without reading its logs by eye. This
module turns one run into one of three states:

``failed_training``
    The student did not reproduce the taught examples, or the run never
    updated the weights. Nothing was learned and nothing was memorised.
``memorized_only``
    The student reproduced the taught examples with correctly terminated
    answers but failed the held-out examination, or reproduced answers that
    disagree with the verified oracle. The lesson was memorised; the mapping
    was not learned.
``learned_mapping``
    The student reproduced the taught examples *and* answered the held-out
    examination correctly, with terminated answers, better than the best
    constant-label control.

The classifier is deliberately fail-closed: a missing measurement is a failure,
never a silent pass.
"""
from __future__ import annotations

from collections import Counter

DEFAULT_THRESHOLDS = {
    'teaching_reproduction': 0.95,
    'held_out_exam': 0.95,
    'loss_drop': 0.5,
    'baseline_margin': 0.0,
}

FAILED_TRAINING = 'failed_training'
MEMORIZED_ONLY = 'memorized_only'
LEARNED_MAPPING = 'learned_mapping'


def constant_label_accuracy(records) -> float:
    """Accuracy of the best single constant answer on these prompts.

    A student that ignores its input and always emits one answer cannot beat
    this number, so it is the floor a real mapping has to clear.
    """
    if not records:
        raise ValueError('no readiness records')
    counts = Counter(record.answer for record in records)
    return max(counts.values()) / len(records)


def _terminated(score: dict) -> bool:
    """Every answer of this score ended with the answer delimiter."""
    total = score.get('total', 0)
    if not total:
        return False
    return score.get('terminated', 0) == total


def readiness_verdict(*, training: dict, teaching: dict, teaching_oracle: dict,
                       exam: dict, baseline_accuracy: float,
                       thresholds: dict | None = None,
                       loss_evidence_available: bool = True,
                       teaching_oracle_verified: bool = True) -> dict:
    """Classify one readiness run into failed, memorised or learned.

    `loss_evidence_available` is for a checkpoint that is judged after the
    fact, when the run's loss history no longer exists: the loss check is then
    reported as unverified instead of failed, and the verdict says so.

    `teaching_oracle_verified` states that the taught answers were checked
    against an independently recomputed answer key. When the key could not be
    recomputed the check is unverified, and the verdict refuses to report a
    learned mapping: an unverified oracle is not evidence.
    """
    limits = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        limits.update(thresholds)
    if not 0.0 <= baseline_accuracy <= 1.0:
        raise ValueError('invalid constant-label baseline')
    steps = int(training.get('optimizer_steps_applied', 0))
    iterations = int(training.get('loop_iterations', 0))
    changed = int(training.get('changed_parameter_tensors', 0))
    first_loss = training.get('first_answer_loss')
    final_loss = training.get('final_answer_loss')
    loss_drop = (None if first_loss is None or final_loss is None
                 else float(first_loss) - float(final_loss))
    checks = {
        'optimizer_steps_applied': steps > 0,
        'weights_changed': changed > 0,
        'answer_loss_decreased': (None if not loss_evidence_available
                                  else (loss_drop is not None
                                        and loss_drop >= limits['loss_drop'])),
        'teaching_reproduced': (teaching.get('accuracy', 0.0) >= limits['teaching_reproduction']
                                 and _terminated(teaching)),
        'teaching_matches_oracle': (bool(teaching_oracle_verified)
                                     and teaching_oracle.get('accuracy', 0.0)
                                     >= limits['teaching_reproduction']
                                     and _terminated(teaching_oracle)),
        'held_out_exam_passed': (exam.get('accuracy', 0.0) >= limits['held_out_exam']
                                 and _terminated(exam)),
        'answers_terminated': _terminated(exam),
        'input_dependent': exam.get('accuracy', 0.0) > baseline_accuracy + limits['baseline_margin'],
    }
    reasons: list[str] = []
    if not checks['optimizer_steps_applied']:
        reasons.append('no_optimizer_step_applied')
    if not checks['weights_changed']:
        reasons.append('no_parameter_change')
    if checks['answer_loss_decreased'] is None:
        reasons.append('answer_loss_not_verifiable')
    elif not checks['answer_loss_decreased']:
        reasons.append('answer_loss_not_decreased')
    if not checks['teaching_reproduced']:
        reasons.append('teaching_examples_not_reproduced')
    if not teaching_oracle_verified:
        reasons.append('teaching_answer_key_not_independently_verified')
    elif checks['teaching_reproduced'] and not checks['teaching_matches_oracle']:
        reasons.append('taught_answers_disagree_with_oracle')
    if not checks['held_out_exam_passed']:
        reasons.append('held_out_exam_failed')
    if not checks['input_dependent']:
        reasons.append('constant_label_control_not_beaten')
    if not checks['answers_terminated']:
        reasons.append('answers_not_terminated')
    if not checks['optimizer_steps_applied'] or not checks['weights_changed'] \
            or checks['answer_loss_decreased'] is False or not checks['teaching_reproduced']:
        state = FAILED_TRAINING
    elif not teaching_oracle_verified or not checks['teaching_matches_oracle'] \
            or not checks['held_out_exam_passed'] or not checks['input_dependent']:
        state = MEMORIZED_ONLY
    else:
        state = LEARNED_MAPPING
    return {
        'state': state,
        'reasons': reasons,
        'checks': checks,
        # False when a check could not be evaluated from the available evidence.
        'fully_verified': (checks['answer_loss_decreased'] is not None
                           and bool(teaching_oracle_verified)),
        'thresholds': limits,
        'metrics': {
            'teaching_accuracy': teaching.get('accuracy', 0.0),
            'teaching_oracle_accuracy': teaching_oracle.get('accuracy', 0.0),
            'exam_accuracy': exam.get('accuracy', 0.0),
            'exam_termination_rate': exam.get('termination_rate', 0.0),
            'constant_label_baseline_accuracy': baseline_accuracy,
            'answer_loss_drop': loss_drop,
            'optimizer_steps_applied': steps,
            'loop_iterations': iterations,
            'changed_parameter_tensors': changed,
        },
        'claims_not_made': [
            'no curriculum mastery, K0/K1/K2 credit or Academy graduation',
            'no claim about symbols outside the readiness alphabet or longer operands',
            'no efficiency, transfer or continual-learning claim',
        ],
    }
