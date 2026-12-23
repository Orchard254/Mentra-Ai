"""New-lesson continuation from accepted V2 weights, rehearsal and gated rollback."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

from ..artifacts.language import atomic_json, load, restore_model
from ..curriculum.planner import RetentionPolicy, accepted, ledger_lock, record_decision
from ..data.documents import STAGES, windows
from ..evaluation.language import next_token_metrics
from ..inference.language import _sample_raw
from ..tokenization.bpe import ByteBPE
from .language import LanguageOptions, train

def _continuation_sample(model, tokenizer: ByteBPE, prompt: str, checkpoint_state: dict) -> dict:
    """Keep internal reasoning trajectories out of continuation reports."""
    exposure = checkpoint_state.get(
        "curriculum_exposure", checkpoint_state.get("protocol", {}).get("stages", ())
    )
    if "reasoning" in exposure:
        return {
            "status": "withheld",
            "reason": "reasoning-phase telemetry is not exposed by continuation reports",
        }
    return _sample_raw(model, tokenizer, prompt, max_new_tokens=24)




def retention_metrics(model, records: list[dict], tokenizer: ByteBPE, ids: tuple[str, ...], length: int) -> dict:
    found = [d for d in records if d['id'] in ids]
    if len(found) != len(ids) or any(d['split'] != 'development' for d in found):
        raise ValueError('missing/misclassified prior development sources')
    return {stage: next_token_metrics(model, windows([d for d in found if d['stage'] == stage],
             tokenizer, length, split='development')) for stage in sorted({d['stage'] for d in found})}


def continue_lesson(records: list[dict], tokenizer: ByteBPE, output: str | Path,
                    options: LanguageOptions, ledger: str | Path,
                    policy: RetentionPolicy | None = None,
                    qualification: dict | None = None) -> dict:
    policy = policy or RetentionPolicy()
    with ledger_lock(ledger) as directory:
        parent = accepted(directory)
        state = load(parent['checkpoint'], expected_sha256=parent['checkpoint_sha256'])
        if options.lesson_id == state['lesson_id']:
            raise ValueError('new lesson requires a different lesson ID; use exact recovery instead')
        if state['tokenizer_sha256'] != tokenizer.sha256:
            raise ValueError('new lesson cannot change the frozen tokenizer lineage')
        parent_config = state['config']
        if parent_config['profile'] != options.profile:
            allowed_extension = (
                parent_config['profile'] == 'foundation' and options.profile == 'student'
                and parent_config['vocab_size'] == 4096
                and parent_config['n_layers'] == 4
                and parent_config['d_model'] == 256
                and parent_config['n_heads'] == 4
                and parent_config['intermediate'] == 768
                and parent_config['context_size'] == 512
            )
            if not allowed_extension:
                raise ValueError('only the approved foundation-to-student RoPE context extension is permitted')
        if asdict(policy) != parent['policy']:
            raise ValueError('changing curriculum acceptance policy requires a documented amendment')
        available = {d['id']: d['sha256'] for d in records}
        if any(available.get(row[0]) != row[1] for row in state['sources']['receipts']):
            raise ValueError('previous accepted source hash changed or disappeared')
        exposed = state.get('curriculum_exposure', state['protocol']['stages'])
        if max(STAGES.index(s) for s in options.stages) > max(STAGES.index(s) for s in exposed) + 1:
            raise ValueError('cannot skip development curriculum prerequisites')
        if options.profile != 'smoke' and 'metacognition' in options.stages and 'metacognition' not in exposed:
            prior_plan = state['protocol'].get('reasoning_plan') or {}
            if prior_plan.get('stage') not in ('full', 'targeted'):
                raise ValueError('metacognition requires accepted full reasoning qualification')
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
        if options.profile == 'student' and state['config']['profile'] == 'foundation':
            from ..modeling.language import LanguageConfig
            extended = LanguageConfig.student()
            origin['config'] = asdict(extended)
            origin['protocol'] = {**state['protocol'], 'profile': 'student'}
            if not all(origin['config'][key] == state['config'][key]
                       for key in ('vocab_size', 'n_layers', 'd_model', 'n_heads', 'intermediate')):
                raise RuntimeError('context extension unexpectedly changed student parameter shapes')
        model = restore_model(state)
        retention_length = min(options.sequence_length, state['config']['context_size'])
        before = retention_metrics(model, records, tokenizer, retention_ids, retention_length)
        prior_sample = _continuation_sample(model, tokenizer, 'The', state)
        atomic_json({'parent': parent, 'policy': asdict(policy), 'options': asdict(options),
                     'retention_before': before, 'replay_percent': 15, 'optimizer_reset': True},
                    Path(output) / 'continuation-preregistration.json')
        report = train(records, tokenizer, output, options, _continuation=origin)
        child = load(report['checkpoint'])
        candidate_model = restore_model(child)
        after = retention_metrics(candidate_model, records, tokenizer, retention_ids, retention_length)
        decision = record_decision(directory, report['checkpoint'], child, before=before, after=after,
                                   policy=policy, parent=parent, qualification=qualification)
        result = {**report, 'decision': decision, 'retention_before': before, 'retention_after': after,
                  'sample_before': prior_sample, 'sample_after': _continuation_sample(candidate_model, tokenizer, 'The', child),
                  'accepted_checkpoint': accepted(directory)['checkpoint'],
                  'rollback': decision['status'] == 'rejected'}
        atomic_json(result, Path(output) / 'continuation-report.json')
        return result


def review_candidate(records: list[dict], tokenizer: ByteBPE, checkpoint: str | Path,
                     ledger: str | Path, qualification: dict | None = None) -> dict:
    """Review a completed recovered lesson without resetting or retraining it."""
    with ledger_lock(ledger) as directory:
        parent = accepted(directory)
        state = load(parent['checkpoint'], expected_sha256=parent['checkpoint_sha256'])
        child = load(checkpoint)
        if not child['parent'] or child['parent']['sha256'] != parent['checkpoint_sha256']:
            raise ValueError('recovered candidate does not belong to current accepted parent')
        same_parameterization = all(child['config'].get(key) == state['config'].get(key) for key in (
            'vocab_size', 'n_layers', 'd_model', 'n_heads', 'intermediate', 'dropout', 'norm_eps', 'rope_base'
        ))
        if child['tokenizer_sha256'] != tokenizer.sha256 or not same_parameterization:
            raise ValueError('recovered candidate tokenizer/model parameterization mismatch')
        available = {d['id']: d['sha256'] for d in records}
        if any(available.get(row[0]) != row[1] for row in child['sources']['receipts']):
            raise ValueError('candidate sources changed')
        replay_unit = child.get('replay_unit', 'rows' if child['protocol'].get('answer_masked') else 'tokens')
        presentations_per_step = (child['protocol']['batch_size'] if replay_unit in {'examples', 'rows'}
                                  else child['protocol']['batch_size'] * child['protocol']['sequence_length'])
        presentations = child['step'] * presentations_per_step
        replay_pct = child.get('replay_policy_percent', 15)
        if (child['replay_presented'] != presentations * replay_pct // 100 or
            child['replay_presented'] + child['new_presented'] != presentations):
            raise ValueError('recovered candidate replay accounting mismatch')
        ids = tuple(sorted({row[0] for row in state['sources']['receipts'] if row[2] == 'development'}))
        length = min(child['protocol']['sequence_length'], state['config']['context_size'])
        before = retention_metrics(restore_model(state), records, tokenizer, ids, length)
        after = retention_metrics(restore_model(child), records, tokenizer, ids, length)
        return record_decision(directory, checkpoint, child, before=before, after=after,
                               policy=RetentionPolicy(**parent['policy']), parent=parent,
                               qualification=qualification)
