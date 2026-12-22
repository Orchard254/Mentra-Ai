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


# Autonomous controller helpers. These diagnose training signals; they do not certify mastery.
import math
from pathlib import Path


def diagnose_learning(history: list[dict], min_delta: float = 0.001) -> dict:
    """Classify observable loss trends and identify weak sampled reasoning phases/domains."""
    if len(history) < 2:
        return {"status": "insufficient_evidence", "next_lesson_recommendation": "collect_more_evaluations"}
    try:
        train = [float(row["train"]["loss"]) for row in history]
        development = [float(row["development"]["loss"]) for row in history]
    except (KeyError, TypeError, ValueError):
        return {"status": "invalid_metrics", "next_lesson_recommendation": "inspect_evaluation_records"}
    if any(not math.isfinite(value) for value in train + development):
        return {"status": "invalid_metrics", "next_lesson_recommendation": "stop_and_inspect_nonfinite_metrics"}
    train_up = train[-1] < train[0] - min_delta
    dev_up = development[-1] < development[0] - min_delta
    recent = list(zip(train[-3:], development[-3:]))
    overfit = len(recent) == 3 and all(
        recent[i][0] < recent[i - 1][0] - min_delta
        and recent[i][1] > recent[i - 1][1] + min_delta for i in (1, 2)
    )
    unstable = len(recent) == 3 and all(
        recent[i][0] > recent[i - 1][0] + min_delta
        and recent[i][1] > recent[i - 1][1] + min_delta for i in (1, 2)
    )
    if overfit:
        status, next_step = "overfitting", "review_training_diversity_and_select_best_checkpoint"
    elif unstable:
        status, next_step = "unstable_learning", "stop_and_review_optimization_and_data"
    elif not train_up and not dev_up:
        status, next_step = "underfitting_suspected", "inspect_data_alignment_and_optimization"
    elif train_up and not dev_up:
        status, next_step = "overfitting_risk", "apply_bounded_rate_adjustment_and_reassess"
    elif train_up and dev_up:
        status, next_step = "effective_learning_signal", "qualify_transfer_and_retention"
    else:
        status, next_step = "mixed_progress", "inspect_phase_and_domain_diagnostics"
    latest = history[-1]
    phase_values = latest.get("development", {}).get("phase_losses", {})
    phase_rank = sorted(
        ({"phase": key, "loss": value} for key, value in phase_values.items()
         if isinstance(value, (int, float)) and math.isfinite(value)),
        key=lambda item: item["loss"], reverse=True,
    )
    domain_values = latest.get("domain_metrics", {}).get("development", {})
    domain_rank = sorted(
        ({"domain": key, "loss": value["loss"], "rows": value["rows"]}
         for key, value in domain_values.items()
         if isinstance(value, dict) and isinstance(value.get("loss"), (int, float))
         and math.isfinite(value["loss"]) and value.get("rows", 0) >= 2),
        key=lambda item: item["loss"], reverse=True,
    )
    return {
        "status": status,
        "training_loss": {"initial": train[0], "latest": train[-1], "improved": train_up},
        "development_loss": {"initial": development[0], "latest": development[-1], "improved": dev_up},
        "overfitting_pattern_detected": overfit,
        "instability_pattern_detected": unstable,
        "weakest_phases_by_development_loss": phase_rank,
        "weakest_sampled_domains_by_development_loss": domain_rank,
        "next_lesson_targets": {
            "weakest_phase": phase_rank[0] if phase_rank else None,
            "weakest_sampled_domain": domain_rank[0] if domain_rank else None,
        },
        "next_lesson_recommendation": next_step,
        "interpretation_limit": "loss trends diagnose training behaviour; they do not prove reasoning mastery",
    }


def initial_learning_control(history: list[dict], saved: dict | None, min_delta: float) -> dict:
    """Restore controller counters exactly, or initialize them for a fresh/legacy run."""
    if isinstance(saved, dict) and isinstance(saved.get("learning_control"), dict):
        control = dict(saved["learning_control"])
        control["actions"] = list(control.get("actions", ()))
        return control
    evaluated = [row for row in history if int(row["step"]) > 0]
    if not evaluated:
        return {
            "best_development_loss": float("inf"), "best_step": 0, "best_checkpoint": None,
            "patience_count": 0, "learning_rate_scale": 1.0, "learning_rate_reductions": 0,
            "actions": [], "last_action": "initialized", "min_delta": min_delta,
        }
    best = min(evaluated, key=lambda row: float(row["development"]["loss"]))
    return {
        "best_development_loss": float(best["development"]["loss"]),
        "best_step": int(best["step"]),
        "best_checkpoint": f"step-{int(best['step']):08d}.pt",
        "patience_count": 0, "learning_rate_scale": 1.0, "learning_rate_reductions": 0,
        "actions": [], "last_action": "restored_from_history", "min_delta": min_delta,
    }


def prepare_learning_control(history: list[dict], saved: dict | None, options,
                             output: str | Path, start: int, stop_after: int | None) -> tuple[dict, int]:
    """Restore controller state and validate the best-step checkpoint before continuing."""
    control = initial_learning_control(history, saved, options.early_stopping_min_delta)
    name = control.get("best_checkpoint")
    if name and (Path(name).name != name or not (Path(output) / name).is_file()):
        raise ValueError("best-evaluation checkpoint is missing; recovery cannot select safely")
    stop = start if saved and saved.get("early_stopped") else (stop_after or options.total_steps)
    if start >= stop and not (saved and (
        saved.get("early_stopped") is True or start >= options.total_steps
    )):
        raise ValueError("no remaining optimizer steps in requested run")
    return control, stop


def update_learning_control(history: list[dict], control: dict, *, step: int,
                            patience: int, min_delta: float) -> tuple[dict, dict, str]:
    """Apply limited corrective actions and preserve every decision for exact recovery."""
    dev_loss = float(history[-1]["development"]["loss"])
    improved = dev_loss < control["best_development_loss"] - min_delta
    if improved:
        control.update(best_development_loss=dev_loss, best_step=step,
                       best_checkpoint=f"step-{step:08d}.pt", patience_count=0)
    else:
        control["patience_count"] += 1
    diagnosis = diagnose_learning(history, min_delta)
    if diagnosis["status"] in {"overfitting", "unstable_learning"}:
        action = "stop_overfitting" if diagnosis["status"] == "overfitting" else "stop_unstable"
    elif control["patience_count"] >= patience:
        if diagnosis["status"] == "underfitting_suspected":
            action = "stop_underfitting"
        elif control["learning_rate_reductions"] < 2:
            control["learning_rate_scale"] *= 0.5
            control["learning_rate_reductions"] += 1
            control["patience_count"] = 0
            action = "reduce_learning_rate"
        else:
            action = "stop_plateau"
    else:
        action = "continue"
    control["last_action"] = action
    control["actions"].append({
        "step": step, "action": action, "development_improved": improved,
        "patience_count": control["patience_count"],
        "learning_rate_scale": control["learning_rate_scale"], "diagnosis": diagnosis["status"],
    })
    return control, diagnosis, action


def build_learning_report(history: list[dict], control: dict, *, steps: int,
                          selected_step: int, completed: bool, early_stopped: bool) -> dict:
    diagnosis = diagnose_learning(history, float(control.get("min_delta", 0.001)))
    return {
        "schema": "mentra-autonomous-learning-report-v1",
        "status": "candidate_complete" if completed else "training_incomplete",
        "training_steps_completed": steps, "selected_checkpoint_step": selected_step,
        "early_stopped": early_stopped, "best_development_loss": control["best_development_loss"],
        "learning_rate_scale": control["learning_rate_scale"],
        "learning_rate_reductions": control["learning_rate_reductions"],
        "diagnosis": diagnosis, "controller_actions": control["actions"],
        "next_lesson_recommendation": diagnosis["next_lesson_recommendation"],
        "qualification_required": True,
        "qualification_note": "independent transfer and prior-skill retention qualification remain mandatory",
    }
