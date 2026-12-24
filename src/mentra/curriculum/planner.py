"""Hash-verified V2 development acceptance ledger, separate from V1 mastery."""
from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import atomic_json, load, restore_model
from ..tokenization.bpe import digest


@dataclass(frozen=True)
class RetentionPolicy:
    max_loss_increase: float = .25
    min_new_improvement: float = 0.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) and x >= 0 for x in (self.max_loss_increase, self.min_new_improvement)):
            raise ValueError('invalid preregistered retention policy')


def _sha256_value(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _lesson_qualification_reasons(qualification: dict, checkpoint_sha256: str,
                                  parent: dict | None) -> list[str]:
    """Validate independently reviewed transfer and retention evidence; never trust a pass flag."""
    reasons = []
    if qualification.get("schema") != "mentra-lesson-qualification-v1":
        return ["unsupported_lesson_qualification_schema"]
    if qualification.get("candidate_checkpoint_sha256") != checkpoint_sha256:
        reasons.append("qualification_candidate_checkpoint_mismatch")
    if not _sha256_value(qualification.get("plan_sha256")):
        reasons.append("qualification_plan_hash_missing_or_invalid")
    reviewer = qualification.get("reviewed_by")
    if not isinstance(reviewer, str) or not reviewer.strip():
        reasons.append("qualification_reviewer_missing")

    transfer = qualification.get("transfer")
    if not isinstance(transfer, dict) or not _sha256_value(transfer.get("probe_sha256")):
        reasons.append("independent_transfer_probe_missing_or_unhashed")
    else:
        categories = transfer.get("categories")
        if not isinstance(categories, dict) or not categories:
            reasons.append("independent_transfer_categories_missing")
        else:
            for name, metric in categories.items():
                if not isinstance(name, str) or not name.strip() or not isinstance(metric, dict):
                    reasons.append("invalid_transfer_category")
                    continue
                items, correct = metric.get("items"), metric.get("correct")
                minimum_items, minimum_accuracy = metric.get("minimum_items"), metric.get("minimum_accuracy")
                if (type(items) is not int or type(correct) is not int or type(minimum_items) is not int
                        or items < 1 or correct < 0 or correct > items or minimum_items < 1
                        or not isinstance(minimum_accuracy, (int, float))
                        or isinstance(minimum_accuracy, bool) or not math.isfinite(minimum_accuracy)
                        or not 0 <= minimum_accuracy <= 1):
                    reasons.append("invalid_transfer_category_metrics:" + name)
                    continue
                if items < minimum_items or correct / items < minimum_accuracy:
                    reasons.append("transfer_category_failed:" + name)

    retention = qualification.get("retention")
    if not isinstance(retention, dict) or not _sha256_value(retention.get("probe_sha256")):
        reasons.append("prior_skill_retention_probe_missing_or_unhashed")
    else:
        if parent is None or retention.get("baseline_checkpoint_sha256") != parent.get("checkpoint_sha256"):
            reasons.append("retention_baseline_is_not_the_accepted_parent")
        categories = retention.get("categories")
        if not isinstance(categories, dict) or not categories:
            reasons.append("prior_skill_retention_categories_missing")
        else:
            for name, metric in categories.items():
                if not isinstance(name, str) or not name.strip() or not isinstance(metric, dict):
                    reasons.append("invalid_retention_category")
                    continue
                baseline, retained = metric.get("baseline_mastered"), metric.get("retained")
                minimum_items, minimum_accuracy = metric.get("minimum_items"), metric.get("minimum_accuracy")
                if (type(baseline) is not int or type(retained) is not int or type(minimum_items) is not int
                        or baseline < 1 or retained < 0 or retained > baseline or minimum_items < 1
                        or not isinstance(minimum_accuracy, (int, float))
                        or isinstance(minimum_accuracy, bool) or not math.isfinite(minimum_accuracy)
                        or not 0 <= minimum_accuracy <= 1):
                    reasons.append("invalid_retention_category_metrics:" + name)
                    continue
                if baseline < minimum_items or retained / baseline < minimum_accuracy:
                    reasons.append("retention_category_failed:" + name)
    return reasons


def verdict(state: dict, before: dict, after: dict, policy: RetentionPolicy) -> tuple[bool, list[str]]:
    first = state['loss_history'][0]
    last = state.get('selected_metrics', state['loss_history'][-1])
    reasons = []
    completed_steps = state.get('training_steps_completed', state['step'])
    budget_complete = (state.get('early_stopped') is True or
                       completed_steps >= state['protocol']['total_steps'])
    if not budget_complete or state['step'] < 1:
        reasons.append('incomplete_lesson_budget')
    if (state.get("early_stopping_reason") == "stop_invalid_metrics" or
            state.get("learning_control", {}).get("last_action") == "stop_invalid_metrics"):
        reasons.append("invalid_evaluation_evidence")
    if state.get("parent") is not None and state.get("config", {}).get("profile") != "smoke":
        from ..evaluation.learning_control import validate_replay_receipt
        try:
            validate_replay_receipt(state, require_exposure=True)
        except (ValueError, KeyError, TypeError):
            reasons.append("replay_policy_or_exposure_failed")
    if state['weights_sha256'] == state['initial_weights_sha256']:
        reasons.append('no_native_update')
    for split in ('train', 'development'):
        a, b = first[split]['loss'], last[split]['loss']
        if not math.isfinite(a) or not math.isfinite(b) or b >= a - policy.min_new_improvement:
            reasons.append(split + '_did_not_improve')
    if set(before) != set(after):
        reasons.append('missing_prior_stage_coverage')
    for stage, metrics in before.items():
        current = after.get(stage, {})
        a, b = metrics.get('loss', float('nan')), current.get('loss', float('nan'))
        if (not math.isfinite(a) or not math.isfinite(b) or
            b > a + policy.max_loss_increase or metrics.get('source_sha256') != current.get('source_sha256')):
            reasons.append('retention_failed:' + stage)
    return not reasons, reasons


@contextmanager
def ledger_lock(directory: str | Path):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / '.ledger-lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        yield directory
    finally:
        os.close(descriptor)
        lock.unlink()


def accepted(directory: str | Path) -> dict:
    path = Path(directory) / 'accepted.json'
    record = json.loads(path.read_text())
    if record.get('schema') != 'mentra-v2-development-acceptance' or record.get('status') != 'accepted_development':
        raise ValueError('invalid V2 development acceptance record')
    if record['digest'] != digest({k: v for k, v in record.items() if k != 'digest'}):
        raise ValueError('acceptance ledger digest mismatch')
    state = load(record['checkpoint'], expected_sha256=record['checkpoint_sha256'])
    if record['weights_sha256'] != state['weights_sha256']:
        raise ValueError('accepted weight identity mismatch')
    return record


def record_decision(directory: Path, checkpoint: str | Path, state: dict, *, before: dict,
                    after: dict, policy: RetentionPolicy, parent: dict | None, qualification: dict | None = None) -> dict:
    ok, reasons = verdict(state, before, after, policy)
    if qualification is None:
        if parent is not None:
            reasons.append('missing_independent_mastery_and_retention_qualification')
        elif state['lesson_id'].startswith('V2/Academy/'):
            reasons.append('missing_academy_task_qualification')
    elif qualification.get('schema') == 'mentra-academy-qualification-v1':
        if (not state['lesson_id'].startswith('V2/Academy/') or
            qualification.get('passed') is not True or qualification.get('reasons') != []):
            reasons.append('academy_task_qualification_failed')
        if not _sha256_value(qualification.get('plan_sha256')):
            reasons.append('invalid_academy_qualification_plan_hash')
    else:
        checkpoint_hash = file_sha256(checkpoint)
        reasons.extend(_lesson_qualification_reasons(qualification, checkpoint_hash, parent))
    reasoning_comparison = None
    if 'reasoning' in state['protocol']['stages'] and state['config']['profile'] != 'smoke':
        from ..evaluation.reasoning import qualification_reasons
        extra, reasoning_comparison = qualification_reasons(
            state['protocol'].get('reasoning_plan'), qualification or {}, file_sha256(checkpoint))
        reasons.extend(extra)
    ok = not reasons
    if parent is not None:
        actual = accepted(directory)
        if actual['digest'] != parent['digest'] or state['parent']['sha256'] != parent['checkpoint_sha256']:
            raise ValueError('accepted parent moved or child parent mismatch')
        if state['initial_weights_sha256'] != parent['weights_sha256']:
            raise ValueError('child did not inherit exact accepted parent weights')
    elif (directory / 'accepted.json').exists() or state['parent'] is not None:
        raise ValueError('root initialization cannot replace an accepted lineage')
    record = {'schema': 'mentra-v2-development-acceptance', 'status': 'accepted_development' if ok else 'rejected',
              'checkpoint': str(Path(checkpoint).resolve()), 'checkpoint_sha256': file_sha256(checkpoint),
              'weights_sha256': state['weights_sha256'], 'lesson_id': state['lesson_id'],
              'parent_checkpoint_sha256': parent['checkpoint_sha256'] if parent else None,
              'previous_decision_digest': parent['digest'] if parent else None,
              'policy': asdict(policy), 'retention_before': before, 'retention_after': after,
              'reasons': reasons, 'profile': state['config']['profile'],
              'scope': 'development continuation only; not V1/F2/K0 or sentence mastery',
              'review': 'owner-authorized self-review, not independent confirmation'}
    if qualification is not None:
        record['academy_qualification' if qualification.get('schema') == 'mentra-academy-qualification-v1'
               else 'lesson_qualification'] = qualification
    if reasoning_comparison is not None:
        record['reasoning_comparison'] = reasoning_comparison
    record['digest'] = digest(record)
    destination = directory / ('decision-' + record['digest'] + '.json')
    if destination.exists():
        raise ValueError('decision already exists')
    atomic_json(record, destination)
    if ok:
        atomic_json(record, directory / 'accepted.json')
    return record


def register_root(checkpoint: str | Path, directory: str | Path,
                  policy: RetentionPolicy | None = None, qualification: dict | None = None) -> dict:
    policy = policy or RetentionPolicy()
    state = load(checkpoint)
    if tuple(state['protocol']['stages']) != ('letters',):
        raise ValueError('development root must begin with the letters/words stage')
    restore_model(state)  # validate tied weights, strict shapes and measured weight digest
    with ledger_lock(directory) as path:
        return record_decision(path, checkpoint, state, before={}, after={}, policy=policy,
                               parent=None, qualification=qualification)


def restore_ledger(record_file: str | Path, checkpoint: str | Path, directory: str | Path) -> dict:
    """Relocate one accepted head and preserve every verifiable decision ancestor."""
    record_path = Path(record_file)
    source_directory = record_path.parent
    old = json.loads(record_path.read_text(encoding='utf-8'))
    if (old.get('schema') != 'mentra-v2-development-acceptance' or old.get('status') != 'accepted_development' or
        old.get('digest') != digest({k: v for k, v in old.items() if k != 'digest'})):
        raise ValueError('invalid original acceptance record')
    state = load(checkpoint, expected_sha256=old['checkpoint_sha256'])
    restore_model(state)
    if old['weights_sha256'] != state['weights_sha256']:
        raise ValueError('restored weight identity mismatch')

    ancestors = []
    missing = []
    expected_parent_checkpoint = old.get('parent_checkpoint_sha256')
    previous = old.get('previous_decision_digest')
    seen = {old['digest']}
    while previous:
        if previous in seen:
            raise ValueError('original acceptance ledger contains a cycle')
        seen.add(previous)
        source = source_directory / ('decision-' + previous + '.json')
        if not source.is_file():
            missing.append(previous)
            break
        parent = json.loads(source.read_text(encoding='utf-8'))
        if (parent.get('schema') != 'mentra-v2-development-acceptance'
                or parent.get('status') != 'accepted_development'
                or parent.get('digest') != previous
                or parent['digest'] != digest({k: v for k, v in parent.items() if k != 'digest'})
                or parent.get('checkpoint_sha256') != expected_parent_checkpoint):
            raise ValueError('original acceptance ledger contains an invalid parent decision')
        ancestors.append(parent)
        expected_parent_checkpoint = parent.get('parent_checkpoint_sha256')
        previous = parent.get('previous_decision_digest')

    with ledger_lock(directory) as path:
        if (path / 'accepted.json').exists():
            raise ValueError('restore requires a new ledger directory')
        for ancestor in ancestors:
            atomic_json(ancestor, path / ('decision-' + ancestor['digest'] + '.json'))
        atomic_json(old, path / ('relocation-source-' + old['digest'] + '.json'))
        moved = {k: v for k, v in old.items() if k != 'digest'}
        moved.update(checkpoint=str(Path(checkpoint).resolve()), relocated_from=old['digest'],
                     history_complete=not missing, missing_history_ancestors=missing)
        moved['digest'] = digest(moved)
        atomic_json(moved, path / ('decision-' + moved['digest'] + '.json'))
        atomic_json(moved, path / 'accepted.json')
        return moved
