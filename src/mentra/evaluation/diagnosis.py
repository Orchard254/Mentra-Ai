"""Failure diagnosis: why a lesson attempt did not produce a reusable skill.

A failed lesson is not one thing. This module names the possibilities that the
available evidence can separate, and refuses to name one when the evidence is
missing:

``failed_training``
    The weights did not move: the run never applied an optimizer update.
``training_not_measured``
    The run recorded no evidence that the optimizer moved the weights. This is
    a gap in the record, not a cause.
``teaching_not_reproduced``
    Training ran, but the student did not reproduce the examples it was
    taught, so there is nothing to generalise from.
``memorized_without_generalization``
    The student reproduced the taught examples but fails on unseen items.
    The lesson was memorised; the rule was not learned.
``forgetting``
    The new skill was learned, but a previously *mastered* skill fell below its
    boundary while it was being taught.
``retention_not_measured``
    No retention evidence was supplied, so the attempt cannot be judged
    reusable.
``passed``
    The taught examples were reproduced, the unseen items were answered and no
    earlier mastered skill regressed.

The classifier is fail-closed: every input is required, and a missing or
failed measurement is never a pass. "Mastered" means the parent checkpoint
already reached the threshold on that skill, so a skill the parent never
mastered cannot be reported as forgotten.
"""
from __future__ import annotations

DEFAULT_THRESHOLDS = {'accuracy': 0.95, 'max_retention_drop': 0.05}

FAILED_TRAINING = 'failed_training'
TRAINING_NOT_MEASURED = 'training_not_measured'
TEACHING_NOT_REPRODUCED = 'teaching_not_reproduced'
MEMORIZED_WITHOUT_GENERALIZATION = 'memorized_without_generalization'
FORGETTING = 'forgetting'
RETENTION_NOT_MEASURED = 'retention_not_measured'
PASSED = 'passed'


def _split_measured(split) -> bool:
    return (isinstance(split, dict) and 'accuracy' in split and 'qualifies' in split)


def _failing(split) -> list:
    return [f'{key}={value:.4f}' for key, value in (split.get('failing_metrics') or {}).items()]


def classify_failure(*, training_worked, taught: dict, held_out: dict,
                     retention_drops=(), retention_measured: bool = True,
                     prior_skill_count: int | None = None,
                     thresholds: dict | None = None) -> dict:
    """Classify one lesson attempt from measured evidence.

    `taught` and `held_out` are the measured splits: ``{'accuracy', 'qualifies',
    'failing_metrics'}``. `taught` is judged on aggregate reproduction - did the
    student reproduce what it was taught. `held_out` is judged on aggregate
    accuracy *and* on every required metric, because a skill can look learned
    in aggregate while a hard category still fails.

    `retention_drops` holds one record per previously mastered skill:
    ``{'skill', 'before', 'after', 'established'}``. `established` must be
    stated explicitly; a record without it is ignored, because forgetting may
    only be claimed for a skill the parent had mastered. `prior_skill_count` is
    how many previously accepted skills the attempt was responsible for; if it
    is not `None`, the retention evidence must cover exactly that many skills
    or the attempt cannot be judged reusable.
    """
    limits = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        limits.update(thresholds)
    taught_measured = _split_measured(taught)
    held_out_measured = _split_measured(held_out)
    taught_ok = (taught_measured and float(taught['accuracy']) >= limits['accuracy'])
    held_out_ok = (held_out_measured
                   and float(held_out['accuracy']) >= limits['accuracy']
                   and bool(held_out['qualifies']))
    records = list(retention_drops or ())
    usable = [record for record in records if 'established' in record]
    regressed = [record for record in usable
                 if record['established']
                 and record['before'] - record['after'] > limits['max_retention_drop'] + 1e-9]
    unestablished = [record for record in usable if not record['established']]
    retention_complete = (prior_skill_count is None
                           or len(usable) == prior_skill_count)
    checks = {
        'training_worked': training_worked is True,
        'training_measured': training_worked is not None,
        'taught_reproduced': taught_ok,
        'held_out_generalized': held_out_ok,
        'prior_skills_retained': not regressed,
        'retention_measured': bool(retention_measured) and retention_complete,
        'measurements_complete': (taught_measured and held_out_measured
                                  and training_worked is not None),
    }
    reasons: list[str] = []
    if training_worked is None:
        reasons.append('training_not_measured')
    elif not training_worked:
        reasons.append('no_optimizer_update_applied')
    if not taught_ok:
        reasons.append('taught_examples_not_reproduced')
    if not held_out_ok:
        reasons.append('unseen_items_not_generalized')
        reasons.extend(f'held_out_metric_{item}' for item in _failing(held_out)
                       if held_out_measured)
    if regressed:
        reasons.append('prior_skill_regressed')
    if not checks['retention_measured']:
        reasons.append('retention_not_measured')
    if not checks['measurements_complete']:
        reasons.append('missing_measurement')
    if not checks['training_measured']:
        state = TRAINING_NOT_MEASURED
    elif not checks['training_worked']:
        state = FAILED_TRAINING
    elif not checks['taught_reproduced']:
        state = TEACHING_NOT_REPRODUCED
    elif not checks['held_out_generalized']:
        state = MEMORIZED_WITHOUT_GENERALIZATION
    elif not checks['prior_skills_retained']:
        state = FORGETTING
    elif not checks['retention_measured']:
        state = RETENTION_NOT_MEASURED
    else:
        state = PASSED
    also_present = []
    if state != FORGETTING and regressed:
        also_present.append('prior_skill_regressed')
    if state != MEMORIZED_WITHOUT_GENERALIZATION and taught_ok and not held_out_ok:
        also_present.append('unseen_items_not_generalized')
    if state != TEACHING_NOT_REPRODUCED and not taught_ok:
        also_present.append('taught_examples_not_reproduced')
    return {
        'state': state,
        'reasons': reasons,
        'also_present': also_present,
        'checks': checks,
        'thresholds': limits,
        'regressed_skills': [{'skill': record['skill'], 'before': record['before'],
                              'after': record['after']} for record in regressed],
        'never_established_skills': [{'skill': record['skill'], 'before': record['before'],
                                      'after': record['after']} for record in unestablished],
        'claims_not_made': [
            'no curriculum mastery, promotion or Academy graduation',
            'no claim that a passing state predicts a later lesson',
        ],
    }
