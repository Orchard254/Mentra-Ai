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
    The retention evidence does not cover the declared prior-skill inventory,
    so the attempt cannot be judged reusable.
``passed``
    The taught examples were reproduced, the unseen items were answered and no
    earlier mastered skill regressed.

The classifier is fail-closed. Every input it needs must be supplied:

* the caller must declare the **prior-skill inventory** it is responsible for,
  either as a list of skill names or as an explicit count. An omitted
  inventory is never treated as "there were none";
* the retention records must cover that inventory exactly - a missing row, a
  duplicated row, a row for a skill outside the inventory, or a row that does
  not state whether the parent had mastered the skill, all make the attempt
  unjudgeable rather than passing;
* a skill that the parent never mastered is reported as never established and
  can never be reported as forgotten.

Skills that were measured but never accepted belong to a separate
``historical_skills`` list. They are reported, their retention is never
invented, and they are excluded from the inventory that the coverage check
counts.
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

REQUIRED_RETENTION_FIELDS = ('skill', 'before', 'after', 'established')


def _split_measured(split) -> bool:
    return (isinstance(split, dict) and 'accuracy' in split and 'qualifies' in split)


def _failing(split) -> list:
    return [f'{key}={value:.4f}' for key, value in (split.get('failing_metrics') or {}).items()]


def _declared_inventory(accepted_skills, accepted_skill_count):
    """Resolve the declared prior-skill inventory.

    Returns ``(names, count, problem)``. ``names`` is ``None`` when only a
    count was declared, so the caller cannot cross-check the skill names.
    """
    if accepted_skills is not None and accepted_skill_count is not None:
        names = list(accepted_skills)
        if len(set(names)) != len(names):
            return None, None, 'accepted_skill_inventory_has_duplicates'
        if accepted_skill_count != len(names):
            return None, None, 'accepted_skill_inventory_disagrees_with_count'
        return names, len(names), ''
    if accepted_skills is not None:
        names = list(accepted_skills)
        if len(set(names)) != len(names):
            return None, None, 'accepted_skill_inventory_has_duplicates'
        return names, len(names), ''
    if accepted_skill_count is not None:
        if isinstance(accepted_skill_count, bool) or not isinstance(accepted_skill_count, int):
            return None, None, 'accepted_skill_inventory_count_invalid'
        if accepted_skill_count < 0:
            return None, None, 'accepted_skill_inventory_count_invalid'
        return None, accepted_skill_count, ''
    return None, None, 'accepted_skill_inventory_missing'


def _historical_entries(historical_skills) -> list:
    """Normalise the never-accepted skill list into records."""
    entries = []
    for item in historical_skills or ():
        if isinstance(item, str):
            entries.append({'skill': item})
        elif isinstance(item, dict) and 'skill' in item:
            entries.append(dict(item))
    return entries


def classify_failure(*, training_worked, taught: dict, held_out: dict,
                     accepted_skills=None, accepted_skill_count=None,
                     retention_drops=(), historical_skills=(),
                     retention_measured: bool = True, inventory_source: str = '',
                     thresholds: dict | None = None) -> dict:
    """Classify one lesson attempt from measured evidence.

    `taught` and `held_out` are the measured splits: ``{'accuracy', 'qualifies',
    'failing_metrics'}``. `taught` is judged on aggregate reproduction - did the
    student reproduce what it was taught. `held_out` is judged on aggregate
    accuracy *and* on every required metric, because a skill can look learned
    in aggregate while a hard category still fails.

    `accepted_skills` (a sequence of skill names) or `accepted_skill_count`
    (an explicit integer, ``0`` for a first-skill attempt) declares the
    prior-skill inventory this attempt was responsible for. Exactly one of the
    two must be given; an omitted inventory is never read as "none".

    `retention_drops` holds one record per inventory skill:
    ``{'skill', 'before', 'after', 'established'}``. `established` states
    whether the parent had mastered the skill; a record without it is not
    usable, because forgetting may only be claimed for a mastered skill. The
    records must cover the inventory exactly: no missing row, no duplicated
    row, no row outside the inventory.

    `historical_skills` lists skills that were measured but never accepted.
    They are reported with whatever the caller knows about them and are never
    given an invented retention record.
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
    names, count, inventory_problem = _declared_inventory(accepted_skills,
                                                          accepted_skill_count)
    inventory_provided = inventory_problem != 'accepted_skill_inventory_missing'
    records = [record for record in (retention_drops or ()) if isinstance(record, dict)]
    invalid_rows = [record for record in records
                    if any(field not in record for field in REQUIRED_RETENTION_FIELDS)]
    usable = [record for record in records
              if not any(field not in record for field in REQUIRED_RETENTION_FIELDS)]
    row_skills = [record['skill'] for record in usable]
    duplicates = sorted({skill for skill in row_skills if row_skills.count(skill) > 1})
    historical = _historical_entries(historical_skills)
    historical_names = {entry['skill'] for entry in historical}
    unexpected = sorted(set(row_skills) - set(names)) if names is not None else sorted(
        {skill for skill in row_skills if skill in historical_names})
    missing = sorted(set(names) - set(row_skills)) if names is not None else []
    coverage_complete = (inventory_provided and not inventory_problem
                         and not invalid_rows and not duplicates
                         and not unexpected and not missing
                         and (count is None or len(usable) == count))
    regressed = [record for record in usable
                 if record['established']
                 and record['before'] - record['after'] > limits['max_retention_drop'] + 1e-9]
    never_established = [record for record in usable if not record['established']]
    checks = {
        'training_worked': training_worked is True,
        'training_measured': training_worked is not None,
        'taught_reproduced': taught_ok,
        'held_out_generalized': held_out_ok,
        'prior_skills_retained': not regressed,
        'accepted_skill_inventory_provided': inventory_provided,
        'retention_rows_valid': not invalid_rows,
        'retention_rows_unique': not duplicates,
        'retention_rows_expected': not unexpected and not missing,
        'retention_coverage_complete': coverage_complete,
        'retention_measured': bool(retention_measured) and coverage_complete,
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
    if inventory_problem:
        reasons.append(inventory_problem)
    if invalid_rows:
        reasons.append('invalid_retention_record')
    if duplicates:
        reasons.append('duplicate_retention_record')
    if unexpected:
        reasons.append('unexpected_retention_record')
    if missing:
        reasons.append('missing_retention_record')
    if count is not None and len(usable) != count:
        reasons.append('retention_coverage_mismatch')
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
    elif not checks['retention_measured']:
        state = RETENTION_NOT_MEASURED
    elif not checks['prior_skills_retained']:
        state = FORGETTING
    else:
        state = PASSED
    also_present = []
    if state != FORGETTING and regressed:
        also_present.append('prior_skill_regressed')
    if state != MEMORIZED_WITHOUT_GENERALIZATION and taught_ok and not held_out_ok:
        also_present.append('unseen_items_not_generalized')
    if state != TEACHING_NOT_REPRODUCED and not taught_ok:
        also_present.append('taught_examples_not_reproduced')
    if state != RETENTION_NOT_MEASURED and not checks['retention_measured']:
        also_present.append('retention_not_measured')
    return {
        'state': state,
        'reasons': reasons,
        'also_present': also_present,
        'checks': checks,
        'thresholds': limits,
        'accepted_skill_inventory': {
            'source': inventory_source,
            'count': count,
            'skills': sorted(names) if names is not None else None,
            'declared_by_count_only': names is None and count is not None,
        },
        'regressed_skills': [{'skill': record['skill'], 'before': record['before'],
                              'after': record['after']} for record in regressed],
        'never_established_skills': [{'skill': record['skill'], 'before': record['before'],
                                      'after': record['after']} for record in never_established],
        'historical_skills': historical,
        'retention_rows': [{'skill': record['skill'], 'before': record['before'],
                            'after': record['after'], 'established': record['established']}
                           for record in usable],
        'claims_not_made': [
            'no curriculum mastery, promotion or Academy graduation',
            'no claim that a passing state predicts a later lesson',
        ],
    }
