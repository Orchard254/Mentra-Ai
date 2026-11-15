"""New-lesson continuation from accepted V2 weights, rehearsal and gated rollback."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

from ..artifacts.language import atomic_json, load, restore_model
from ..curriculum.planner import RetentionPolicy, accepted, ledger_lock, record_decision
from ..data.documents import STAGES, windows
from ..evaluation.language import next_token_metrics
from ..inference.language import sample
from ..tokenization.bpe import ByteBPE
from .language import LanguageOptions, train


def retention_metrics(model, records: list[dict], tokenizer: ByteBPE, ids: tuple[str, ...], length: int) -> dict:
    found = [d for d in records if d['id'] in ids]
    if len(found) != len(ids) or any(d['split'] != 'development' for d in found):
        raise ValueError('missing/misclassified prior development sources')
    return {stage: next_token_metrics(model, windows([d for d in found if d['stage'] == stage],
             tokenizer, length, split='development')) for stage in sorted({d['stage'] for d in found})}


def continue_lesson(records: list[dict], tokenizer: ByteBPE, output: str | Path,
                    options: LanguageOptions, ledger: str | Path,
                    policy: RetentionPolicy | None = None, *, snapshot_directory: str | Path | None = None) -> dict:
    policy = policy or RetentionPolicy()
    with ledger_lock(ledger) as directory:
        parent = accepted(directory)
        state = load(parent['checkpoint'], expected_sha256=parent['checkpoint_sha256'])
        if options.lesson_id == state['lesson_id']:
            raise ValueError('new lesson requires a different lesson ID; use exact recovery instead')
        if state['tokenizer_sha256'] != tokenizer.sha256 or state['config']['profile'] != options.profile:
            raise ValueError('new lesson cannot change tokenizer/model lineage')
        if asdict(policy) != parent['policy']:
            raise ValueError('changing curriculum acceptance policy requires a documented amendment')
        available = {d['id']: d['sha256'] for d in records}
        if any(available.get(row[0]) != row[1] for row in state['sources']['receipts']):
            raise ValueError('previous accepted source hash changed or disappeared')
        exposed = state.get('curriculum_exposure', state['protocol']['stages'])
        if max(STAGES.index(s) for s in options.stages) > max(STAGES.index(s) for s in exposed) + 1:
            raise ValueError('cannot skip development curriculum prerequisites')
        old_ids = tuple(sorted({row[0] for row in state['sources']['receipts'] if row[2] == 'train'}))
        retention_ids = tuple(sorted({row[0] for row in state['sources']['receipts'] if row[2] == 'development'}))
        eligible = {d['id'] for d in records if d['stage'] in options.stages and d['split'] == 'train'}
        current_ids = set(options.training_ids) if options.training_ids else eligible - set(old_ids)
        if not current_ids.issubset(eligible):
            raise ValueError('current lesson includes ineligible source IDs')
        options = replace(options, training_ids=tuple(sorted(current_ids)))
        if not current_ids or current_ids.intersection(old_ids) or not old_ids or not retention_ids:
            raise ValueError('new lesson requires distinct current and previous sources with retention coverage')
        origin = {**state, 'replay_ids': old_ids, 'retention_ids': retention_ids,
                  'parent': {'sha256': parent['checkpoint_sha256'], 'weights_sha256': parent['weights_sha256'],
                             'lesson_id': state['lesson_id'], 'path': parent['checkpoint']}}
        model = restore_model(state, device=options.device)
        before = retention_metrics(model, records, tokenizer, retention_ids, options.sequence_length)
        prior_sample = sample(model, tokenizer, 'The', max_new_tokens=24)
        atomic_json({'parent': parent, 'policy': asdict(policy), 'options': asdict(options),
                     'retention_before': before, 'replay_percent': 15, 'optimizer_reset': True},
                    Path(output) / 'continuation-preregistration.json')
        report = train(records, tokenizer, output, options, _continuation=origin, snapshot_directory=snapshot_directory)
        child = load(report['checkpoint'])
        candidate_model = restore_model(child, device=options.device)
        after = retention_metrics(candidate_model, records, tokenizer, retention_ids, options.sequence_length)
        decision = record_decision(directory, report['checkpoint'], child, before=before, after=after,
                                   policy=policy, parent=parent)
        result = {**report, 'decision': decision, 'retention_before': before, 'retention_after': after,
                  'sample_before': prior_sample, 'sample_after': sample(candidate_model, tokenizer, 'The', max_new_tokens=24),
                  'accepted_checkpoint': accepted(directory)['checkpoint'],
                  'rollback': decision['status'] == 'rejected'}
        atomic_json(result, Path(output) / 'continuation-report.json')
        return result


def review_candidate(records: list[dict], tokenizer: ByteBPE, checkpoint: str | Path,
                     ledger: str | Path, *, device: str = 'cpu') -> dict:
    """Review a completed recovered lesson without resetting or retraining it."""
    with ledger_lock(ledger) as directory:
        parent = accepted(directory)
        state = load(parent['checkpoint'], expected_sha256=parent['checkpoint_sha256'])
        child = load(checkpoint)
        if not child['parent'] or child['parent']['sha256'] != parent['checkpoint_sha256']:
            raise ValueError('recovered candidate does not belong to current accepted parent')
        if child['tokenizer_sha256'] != tokenizer.sha256 or child['config'] != state['config']:
            raise ValueError('recovered candidate tokenizer/model mismatch')
        available = {d['id']: d['sha256'] for d in records}
        if any(available.get(row[0]) != row[1] for row in child['sources']['receipts']):
            raise ValueError('candidate sources changed')
        presentations = child['step'] * (child['protocol'].get('labels_per_step') or
                                       child['protocol']['batch_size'] * child['protocol']['sequence_length'])
        if (child['replay_presented'] != presentations * 15 // 100 or
            child['replay_presented'] + child['new_presented'] != presentations):
            raise ValueError('recovered candidate replay accounting mismatch')
        ids = tuple(sorted({row[0] for row in state['sources']['receipts'] if row[2] == 'development'}))
        length = child['protocol']['sequence_length']
        before = retention_metrics(restore_model(state, device=device), records, tokenizer, ids, length)
        after = retention_metrics(restore_model(child, device=device), records, tokenizer, ids, length)
        return record_decision(directory, checkpoint, child, before=before, after=after,
                               policy=RetentionPolicy(**parent['policy']), parent=parent)
