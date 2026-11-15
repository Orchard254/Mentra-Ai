"""Bounded B0→B1→B2 teaching/control study, TRAIN gates and immutable same-student recovery."""
from __future__ import annotations

import json
from pathlib import Path

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import atomic_json, load, restore_model
from ..curriculum.planner import RetentionPolicy, accepted, ledger_lock, record_decision, verdict
from ..data.blanks import audit_separation, teaching_documents, validate_rows, validate_unrelated_controls
from ..data.documents import validate_documents
from ..evaluation.academy import assert_unseen
from ..evaluation.blanks import evaluate, mastery_reasons, old_behavior, readiness
from ..tokenization.bpe import digest
from .continuation import retention_metrics
from .language import LanguageOptions, train


def load_rows(path, split):
    return validate_rows([json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()], split)


def diagnose_train(rows, tokenizer, ledger: Path, output: Path, *, device='cpu', max_new_tokens=48):
    validate_rows(rows, 'train')
    parent = accepted(ledger)
    state = load(parent['checkpoint'], expected_sha256=parent['checkpoint_sha256'])
    if tokenizer.sha256 != state['tokenizer_sha256']: raise ValueError('frozen tokenizer mismatch')
    model = restore_model(state, device=device)
    report = {'schema': 'mentra-blank-train-diagnosis-v1', 'split': 'train', 'parent': parent,
              'weights_sha256': state['weights_sha256'], 'tasks_sha256': digest(rows),
              'results': evaluate(model, tokenizer, rows, max_new_tokens),
              'scope': 'actual TRAIN-only observations, not a grammar diagnosis or heldout score'}
    if output.exists(): raise ValueError('never replace original student observations')
    atomic_json(report, output)
    return report


def run_blank(*, rows, diagnostic, corpus, prior, tokenizer, plan_path: Path, observations_path: Path,
              ledger: Path, output: Path, device='cpu', snapshots: Path | None = None):
    plan = json.loads(plan_path.read_text()); plan_sha = digest(plan)
    if (plan['schema'] != 'mentra-blank-plan-v1' or plan['levels'] != ['B0', 'B1', 'B2']
        or plan['replay_percent'] != 15 or plan['attempts'] != 1 or plan['arms'] !=
        ['demonstrations', 'mistake-explanations', 'unrelated-control']):
        raise ValueError('unsupported blank protocol or prerequisite order')
    validate_rows(rows, 'train'); validate_rows(diagnostic, 'examination')
    if digest(rows) != plan['teaching_sha256'] or digest(diagnostic) != plan['examination_sha256']:
        raise ValueError('preregistered task sources changed')
    audit = audit_separation(rows, diagnostic)
    observations = json.loads(observations_path.read_text())
    if digest(observations) != plan['observations_sha256'] or observations['tasks_sha256'] != digest(rows):
        raise ValueError('actual TRAIN mistake evidence changed')
    records = validate_documents(prior + corpus.records)
    validate_unrelated_controls(records, plan['control_ids'])
    output.mkdir(parents=True, exist_ok=False)
    with ledger_lock(ledger) as directory:
        parent = accepted(directory)
        if (parent['checkpoint_sha256'] != plan['parent_sha256'] or parent['weights_sha256'] != plan['weights_sha256']
            or tokenizer.sha256 != plan['tokenizer_sha256'] or observations['weights_sha256'] != parent['weights_sha256']):
            raise ValueError('protocol/observations do not match accepted student')
        state = load(parent['checkpoint'], expected_sha256=plan['parent_sha256'])
        available = {r['id']: r for r in records}
        if any(available.get(r[0], {}).get('sha256') != r[1] for r in state['sources']['receipts']):
            raise ValueError('accepted prior teaching source changed')
        old_ids = tuple(sorted(r[0] for r in state['sources']['receipts'] if r[2] == 'train'))
        retention_ids = tuple(sorted(r[0] for r in state['sources']['receipts'] if r[2] == 'development'))
        observed = {r['id']: r['output'] for r in observations['results']['items']}
        if set(observed) != {r['id'] for r in rows}: raise ValueError('incomplete observed TRAIN mistakes')
        docs = {'demonstrations': teaching_documents(rows),
                'mistake-explanations': teaching_documents(rows, observed)}
        for label, documents in docs.items():
            if digest(documents) != plan['arm_documents_sha256'][label]:
                raise ValueError('teacher explanation/source reconstruction differs from preregistration')
            assert_unseen(diagnostic, records + documents, tokenizer)
        old_docs = [available[k] for k in retention_ids]
        def assess(model, tasks):
            return {'tasks': evaluate(model, tokenizer, tasks, plan['max_new_tokens']),
                    'retention': retention_metrics(model, records, tokenizer, retention_ids, plan['length']),
                    'behavior': old_behavior(model, tokenizer, old_docs, plan['old_behavior_prefix_lengths'])}
        atomic_json({'schema': 'mentra-blank-preregistration-v1', 'plan': plan, 'plan_sha256': plan_sha,
                     'parent': parent, 'audit': audit, 'device': device}, output / 'preregistration.json')
        baseline = assess(restore_model(state, device=device), diagnostic)
        atomic_json(baseline, output / 'baseline.json')
        schedule = tuple((level, (i + 1) * plan['steps_per_level']) for i, level in enumerate(plan['levels']))
        options = {}; reports = {}; children = {}; stage_records = []
        total_steps = schedule[-1][1]
        for label in plan['arms']:
            identities = tuple(r['id'] for r in docs[label]) if label in docs else tuple(plan['control_ids'])
            options[label] = LanguageOptions(total_steps=total_steps, sequence_length=plan['length'],
                labels_per_step=plan['labels_per_step'], eval_every=plan['eval_every'],
                stages=('sentences',), training_ids=identities, profile=state['config']['profile'],
                lesson_id='V2/Academy/E-BLANK-001/' + label, device=device,
                objective='answer-only' if label in docs else 'next-token',
                curriculum=schedule if label in docs else (), max_runtime_seconds=plan['max_runtime_seconds_per_stage'])
        origin = {**state, 'replay_ids': old_ids, 'retention_ids': retention_ids,
                  'parent': {'sha256': parent['checkpoint_sha256'], 'weights_sha256': parent['weights_sha256'],
                             'lesson_id': state['lesson_id'], 'path': parent['checkpoint']}}
        for level, end in schedule:
            readiness_reports = {}; stage_ok = True
            for label in plan['arms']:
                arm_records = validate_documents(records + docs.get(label, []))
                prior_report = reports.get(label)
                reports[label] = train(arm_records, tokenizer, output / label, options[label], stop_after=end,
                    resume_from=prior_report['checkpoint'] if prior_report else None,
                    _continuation=None if prior_report else origin,
                    snapshot_directory=snapshots / label if snapshots else None)
                child = load(reports[label]['checkpoint']); children[label] = child
                labels = end * plan['labels_per_step']
                if (child['initial_weights_sha256'] != parent['weights_sha256'] or
                    child['replay_presented'] != labels * 15 // 100 or
                    child['replay_presented'] + child['new_presented'] != labels):
                    raise ValueError('student lineage or matched-budget rehearsal invariant failed')
                if label in docs:
                    subset = [r for r in rows if r['level'] == level and r['approved_for_neural_training']]
                    measured = evaluate(restore_model(child, device=device), tokenizer, subset, plan['max_new_tokens'])
                    ok = readiness(measured, level, plan['train_readiness_min'])
                    readiness_reports[label] = {'passed': ok, 'measurements': measured}
                    stage_ok = stage_ok and ok
            stage_record = {'level': level, 'end_step': end, 'matched_budget': True,
                            'readiness': readiness_reports, 'advance': stage_ok}
            stage_records.append(stage_record)
            atomic_json(stage_record, output / ('stage-' + level + '.json'))
            if not stage_ok: break  # TRAIN-only gate; never examine heldout errors for remediation.
        arms = {}; qualifications = {}; decisions = {}
        for label in plan['arms']:
            assessment = assess(restore_model(children[label], device=device), diagnostic)
            arms[label] = {**assessment, 'training': reports[label], 'checkpoint_sha256': file_sha256(reports[label]['checkpoint'])}
            atomic_json(arms[label], output / (label + '-results.json'))
        for label in docs:
            reasons = mastery_reasons(plan, baseline['tasks'], arms[label]['tasks'], arms['unrelated-control']['tasks'])
            if not all(s['advance'] for s in stage_records) or len(stage_records) != len(schedule):
                reasons.append('prerequisite_readiness_or_budget_incomplete')
            if arms[label]['behavior']['token_accuracy'] < baseline['behavior']['token_accuracy'] - plan['old_behavior_max_drop']:
                reasons.append('old_behavior_regressed')
            _, native_reasons = verdict(children[label], baseline['retention'], arms[label]['retention'], RetentionPolicy(**parent['policy']))
            reasons += native_reasons
            qualifications[label] = {'schema': 'mentra-academy-qualification-v1', 'passed': not reasons,
                                     'reasons': reasons, 'plan_sha256': plan_sha}
        # A fixed declared choice, never pick the best heldout arm: only explanatory candidate can promote.
        label = 'mistake-explanations'
        decisions[label] = record_decision(directory, reports[label]['checkpoint'], children[label],
            before=baseline['retention'], after=arms[label]['retention'], policy=RetentionPolicy(**parent['policy']),
            parent=parent, qualification=qualifications[label])
        report = {'schema': 'mentra-blank-experiment-v1', 'plan_sha256': plan_sha, 'parent': parent,
                  'baseline': baseline, 'arms': arms, 'stages': stage_records, 'qualifications': qualifications,
                  'decision': decisions[label], 'accepted_checkpoint': accepted(directory)['checkpoint'],
                  'rollback': decisions[label]['status'] == 'rejected', 'data_audit': audit,
                  'limitations': ['one bounded seed; public preregistered task, not independent sealed certification',
                      'equal labels/steps; explanatory input-context work differs',
                      'new replacements/frames/instructions are disjoint in task bank, not a claim all words are absent from prior language exposure',
                      'old accepted competencies were public-development loss-based, not grammatical certificates',
                      'B3 and grammar study forbidden until separate prerequisite acceptance']}
        if file_sha256(parent['checkpoint']) != plan['parent_sha256']:
            raise ValueError('accepted weight artifact changed')
        atomic_json(report, output / 'report.json')
        return report
