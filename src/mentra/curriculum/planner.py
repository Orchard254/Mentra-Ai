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


def verdict(state: dict, before: dict, after: dict, policy: RetentionPolicy) -> tuple[bool, list[str]]:
    first, last = state['loss_history'][0], state['loss_history'][-1]
    reasons = []
    # A lesson that converged early (early_stopped=True) is complete even if
    # it did not consume the full declared budget. Otherwise the declared budget
    # must be fully consumed.
    budget_complete = (state.get('early_stopped') is True) or (
        state['step'] == state['protocol']['total_steps'] and state['step'] >= 1)
    if not budget_complete or state['step'] < 1:
        reasons.append('incomplete_lesson_budget')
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
    if state['lesson_id'].startswith('V2/Academy/') and qualification is None:
        reasons.append('missing_academy_task_qualification')
    if qualification is not None:
        if (qualification.get('schema') != 'mentra-academy-qualification-v1' or
            qualification.get('passed') is not True or qualification.get('reasons') != []):
            reasons.append('academy_task_qualification_failed')
        if not isinstance(qualification.get('plan_sha256'), str) or len(qualification['plan_sha256']) != 64:
            raise ValueError('invalid Academy qualification contract identity')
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
        record['academy_qualification'] = qualification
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
    """Relocate an acceptance record to a verified copy; never modify weight bytes."""
    old = json.loads(Path(record_file).read_text())
    if (old.get('schema') != 'mentra-v2-development-acceptance' or old.get('status') != 'accepted_development' or
        old.get('digest') != digest({k: v for k, v in old.items() if k != 'digest'})):
        raise ValueError('invalid original acceptance record')
    state = load(checkpoint, expected_sha256=old['checkpoint_sha256'])
    restore_model(state)
    if old['weights_sha256'] != state['weights_sha256']:
        raise ValueError('restored weight identity mismatch')
    with ledger_lock(directory) as path:
        if (path / 'accepted.json').exists():
            raise ValueError('restore requires a new ledger directory')
        atomic_json(old, path / ('relocation-source-' + old['digest'] + '.json'))
        moved = {k: v for k, v in old.items() if k != 'digest'}
        moved.update(checkpoint=str(Path(checkpoint).resolve()), relocated_from=old['digest'])
        moved['digest'] = digest(moved)
        atomic_json(moved, path / 'accepted.json')
        return moved
