from dataclasses import replace
from pathlib import Path
import hashlib

import pytest
import torch

from mentra.artifacts.language import load
from mentra.training.language import LanguageOptions, learning_rate, train


def _micro_update_source_rows(docs):
    """Pick a TRAIN stage with at least two authorized rows for micro-update tests."""
    stages = sorted({row['stage'] for row in docs if row['split'] == 'train'})
    for stage in stages:
        rows = [row for row in docs if row['split'] == 'train' and row['stage'] == stage]
        if len(rows) >= 2:
            return stage, rows
    raise AssertionError('fixture has no TRAIN stage with two or more source documents')


def test_loss_decreases_and_exact_resume_matches(language_fixture, tmp_path):
    docs, tokenizer = language_fixture
    options = LanguageOptions(profile='smoke', sequence_length=32, total_steps=12, eval_every=6)
    whole = train(docs, tokenizer, tmp_path / 'whole', options)
    part = train(docs, tokenizer, tmp_path / 'recover', options, stop_after=6)
    recovered = train(docs, tokenizer, tmp_path / 'recover', options, resume_from=part['checkpoint'])
    a, b = load(whole['checkpoint']), load(recovered['checkpoint'])
    assert a['weights_sha256'] == b['weights_sha256'] != a['initial_weights_sha256']
    assert a['training_steps_completed'] == b['training_steps_completed'] == 12
    assert a['step'] == a['selected_step'] == b['step'] == b['selected_step'] > 0
    assert a['tokens'] == b['tokens']
    assert torch.equal(a['sampler_rng'], b['sampler_rng'])
    assert a['training_loss_history'] == b['training_loss_history']
    assert a['loss_history'] == b['loss_history']
    assert {k: v for k, v in a['learning_control'].items() if k != 'best_checkpoint_path'} == {
        k: v for k, v in b['learning_control'].items() if k != 'best_checkpoint_path'
    }
    assert a['training_loss_history'][-1]['train']['loss'] < a['training_loss_history'][0]['train']['loss']
    assert a['training_loss_history'][-1]['development']['tokens'] > 0
    assert whole['checkpoint'].endswith('candidate-best.pt')
    assert whole['resume_checkpoint'].endswith('step-00000012.pt')
    for key in a['model']:
        assert torch.equal(a['model'][key], b['model'][key])


def test_recovery_rejects_protocol_tokenizer_and_data_changes(trained_language, tmp_path):
    docs, tokenizer, report = trained_language
    opts = LanguageOptions(profile='smoke', sequence_length=16, total_steps=4, eval_every=4)
    with pytest.raises(ValueError, match='mismatch'):
        train(docs, tokenizer, tmp_path / 'mismatch', replace(opts, total_steps=5), resume_from=report['resume_checkpoint'])
    docs = [dict(d) for d in docs]
    next(d for d in docs if d['stage'] == 'letters')['provenance'] += ' modified'
    with pytest.raises(ValueError, match='mismatch'):
        train(docs, tokenizer, tmp_path / 'mismatch-data', opts, resume_from=report['resume_checkpoint'])


def test_no_update_control_fails_closed(language_fixture, tmp_path, monkeypatch):
    docs, tokenizer = language_fixture
    monkeypatch.setattr(torch.optim.AdamW, 'step', lambda self: None)
    with pytest.raises(RuntimeError, match='no native weight update'):
        train(docs, tokenizer, tmp_path / 'none', LanguageOptions(profile='smoke', sequence_length=8,
              total_steps=1, eval_every=1))
    assert not list((tmp_path / 'none').glob('*.pt'))


def test_schedule_and_options():
    options = LanguageOptions(total_steps=100)
    assert learning_rate(1, options) == 1.5e-4
    assert learning_rate(2, options) == 3e-4
    assert learning_rate(100, options) == pytest.approx(3e-5)
    with pytest.raises(ValueError):
        LanguageOptions(learning_rate=.01)


def test_new_root_requires_explicit_frozen_tokenizer_reuse_for_unseen_train_sources(
        language_fixture, tmp_path):
    docs, tokenizer = language_fixture
    source = next(row for row in docs if row['split'] == 'train')
    added = dict(source)
    added.update({
        'id': source['id'] + '-new-authored-source',
        'text': source['text'] + '\nNew beginner example: Repeat only the word zebra.',
        'family': source['family'] + '-new-source',
        'template_family': source['template_family'] + '-new-source',
    })
    added['sha256'] = hashlib.sha256(added['text'].encode('utf-8')).hexdigest()
    expanded = [*docs, added]
    options = LanguageOptions(profile='smoke', sequence_length=16, total_steps=1, eval_every=1)

    with pytest.raises(ValueError, match='explicit frozen-tokenizer reuse'):
        train(expanded, tokenizer, tmp_path / 'default-policy', options)

    report = train(
        expanded,
        tokenizer,
        tmp_path / 'frozen-tokenizer-reuse',
        replace(options, allow_new_sources_with_frozen_tokenizer=True),
    )
    existing_train = [
        row for row in docs
        if row['split'] == 'train' and row['stage'] == 'letters'
    ]
    assert report['tokenizer_source_coverage'] == {
        'train_sources_total': len(existing_train) + 1,
        'train_sources_in_tokenizer_receipts': sum(
            (row['id'], row['sha256']) in set(tokenizer.sources) for row in existing_train
        ),
        'train_sources_outside_tokenizer_receipts': [added['id']],
        'policy': 'explicit_frozen_tokenizer_reuse',
    }
    assert load(report['checkpoint'])['tokenizer_sha256'] == tokenizer.sha256


def test_teacher_micro_updates_change_source_subset_and_preserve_exact_optimizer_state(language_fixture, tmp_path):
    docs, tokenizer = language_fixture
    stage, train_docs = _micro_update_source_rows(docs)
    first_id, second_id = (row['id'] for row in train_docs[:2])
    origin_run = train(docs, tokenizer, tmp_path / 'parent', LanguageOptions(
        profile='smoke', sequence_length=16, total_steps=1, eval_every=1
    ))
    origin = load(origin_run['checkpoint'])
    origin['replay_ids'] = ()
    origin['retention_ids'] = ()
    origin['parent'] = {'sha256': 'a' * 64, 'weights_sha256': origin['weights_sha256'],
                        'lesson_id': origin['lesson_id'], 'path': origin_run['checkpoint']}
    options = LanguageOptions(profile='smoke', sequence_length=16, total_steps=2, eval_every=2,
                              stages=(stage,), training_ids=(first_id, second_id),
                              lesson_id='V2/Teacher/micro-smoke')
    first_update = {
        'sequence': 1, 'action': 'request_weight_update', 'concept_id': first_id,
        'target_ids': ['target-1'], 'source_ids': [first_id],
        'source_sha256': {first_id: next(row['sha256'] for row in train_docs if row['id'] == first_id)},
        'optimizer_step_start': 1, 'optimizer_step_end': 1,
    }
    first = train(docs, tokenizer, tmp_path / 'micro', options, stop_after=1,
                  _continuation=origin, _micro_training_ids=(first_id,), _teacher_update=first_update)
    second_update = {
        'sequence': 2, 'action': 'request_weight_update', 'concept_id': second_id,
        'target_ids': ['target-2'], 'source_ids': [second_id],
        'source_sha256': {second_id: next(row['sha256'] for row in train_docs if row['id'] == second_id)},
        'optimizer_step_start': 2, 'optimizer_step_end': 2,
    }
    second = train(docs, tokenizer, tmp_path / 'micro', options, resume_from=first['checkpoint'],
                   stop_after=2, _micro_training_ids=(second_id,), _teacher_update=second_update)
    state = load(second['checkpoint'])
    assert state['step'] == second['selected_step']
    assert state['training_steps_completed'] == 2
    assert [item['source_ids'] for item in state['training_instructional_updates']] == [[first_id], [second_id]]
    assert state['training_instructional_updates'][1]['sequence'] == 2
    assert second['weights_sha256'] != origin['weights_sha256']
    with pytest.raises(ValueError, match='next recorded teacher update'):
        train(docs, tokenizer, tmp_path / 'bad-resume', options, resume_from=first['checkpoint'], stop_after=2)


def test_teacher_micro_update_rejects_sources_outside_lesson_scope(language_fixture, tmp_path):
    docs, tokenizer = language_fixture
    stage, train_docs = _micro_update_source_rows(docs)
    first_id, outside_id = train_docs[0]['id'], train_docs[1]['id']
    options = LanguageOptions(profile='smoke', sequence_length=16, total_steps=1, eval_every=1,
                              stages=(stage,), training_ids=(first_id,),
                              lesson_id='V2/Teacher/unsafe-smoke')
    origin_run = train(docs, tokenizer, tmp_path / 'parent', LanguageOptions(
        profile='smoke', sequence_length=16, total_steps=1, eval_every=1
    ))
    origin = load(origin_run['checkpoint'])
    origin['replay_ids'] = ()
    origin['retention_ids'] = ()
    bad = {
        'sequence': 1, 'action': 'request_weight_update', 'concept_id': first_id,
        'target_ids': ['target'], 'source_ids': [outside_id],
        'source_sha256': {outside_id: next(row['sha256'] for row in train_docs if row['id'] == outside_id)},
        'optimizer_step_start': 1, 'optimizer_step_end': 1,
    }
    with pytest.raises(ValueError, match='inside the fixed current TRAIN lesson'):
        train(docs, tokenizer, tmp_path / 'unsafe', options, _continuation=origin,
              _micro_training_ids=(outside_id,), _teacher_update=bad)


def test_learning_diagnosis_detects_overfitting_and_weak_phase_domain():
    from mentra.evaluation.learning_control import diagnose_learning

    history = [
        {'step': 0, 'train': {'loss': 5.0}, 'development': {'loss': 5.0}},
        {'step': 2, 'train': {'loss': 4.0}, 'development': {'loss': 5.2}},
        {'step': 4, 'train': {'loss': 3.0}, 'development': {'loss': 5.5,
         'phase_losses': {'task_analysis': 2.0, 'knowledge_check': 4.0}},
         'domain_metrics': {'development': {'math': {'loss': 5.0, 'rows': 4}}}},
    ]
    result = diagnose_learning(history)
    assert result['status'] == 'overfitting'
    assert result['weakest_phases_by_development_loss'][0]['phase'] == 'knowledge_check'
    assert result['weakest_sampled_domains_by_development_loss'][0]['domain'] == 'math'


def test_learning_controller_adjusts_rate_twice_then_stops():
    from mentra.evaluation.learning_control import initial_learning_control, update_learning_control

    history = [{'step': 0, 'train': {'loss': 5.0}, 'development': {'loss': 5.0}}]
    control = initial_learning_control(history, None, 0.001)
    history.append({'step': 2, 'train': {'loss': 4.8}, 'development': {'loss': 4.0}})
    control, _, action = update_learning_control(history, control, step=2, patience=1, min_delta=0.001)
    assert action == 'continue'
    for step in (4, 6):
        history.append({'step': step, 'train': {'loss': 4.7}, 'development': {'loss': 4.0}})
        control, _, action = update_learning_control(history, control, step=step, patience=1, min_delta=0.001)
        assert action == 'reduce_learning_rate'
    assert control['learning_rate_scale'] == pytest.approx(0.25)
    history.append({'step': 8, 'train': {'loss': 4.6}, 'development': {'loss': 4.0}})
    control, _, action = update_learning_control(history, control, step=8, patience=1, min_delta=0.001)
    assert action == 'stop_plateau'


def test_underfitting_suspicion_stops_for_data_review():
    from mentra.evaluation.learning_control import initial_learning_control, update_learning_control

    history = [{'step': 0, 'train': {'loss': 5.0}, 'development': {'loss': 5.0}}]
    control = initial_learning_control(history, None, 0.001)
    for step in (2, 4):
        history.append({'step': step, 'train': {'loss': 5.0}, 'development': {'loss': 5.0}})
        control, _, action = update_learning_control(history, control, step=step, patience=1, min_delta=0.001)
    assert action == 'stop_underfitting'


def test_training_report_includes_domain_diagnostics(language_fixture, tmp_path):
    from mentra.artifacts.language import load

    docs, tokenizer = language_fixture
    report = train(docs, tokenizer, tmp_path / 'diagnostics', LanguageOptions(
        profile='smoke', sequence_length=16, total_steps=2, eval_every=1, max_eval_rows=8))
    state = load(report['checkpoint'])
    assert report['learning_report']['schema'] == 'mentra-autonomous-learning-report-v1'
    assert report['candidate_complete'] is True
    assert report['checkpoint'].endswith('candidate-best.pt')
    assert set(state['loss_history'][-1]['domain_metrics']['development']) == {
        row.get('domain') if isinstance(row.get('domain'), str) and row.get('domain').strip() else 'unknown'
        for row in docs if row['split'] == 'development'}
    assert state['selected_step'] == report['selected_step']


def test_completed_candidate_finalization_is_idempotent(trained_language):
    docs, tokenizer, report = trained_language
    first = load(report['checkpoint'])
    options = LanguageOptions(**first['protocol'])
    repeated = train(docs, tokenizer, Path(report['checkpoint']).parent, options,
                     resume_from=report['resume_checkpoint'])
    second = load(repeated['checkpoint'])
    assert repeated['candidate_complete'] is True
    assert repeated['checkpoint'] == report['checkpoint']
    assert second['weights_sha256'] == first['weights_sha256']
    assert second['training_loss_history'] == first['training_loss_history']


def test_learning_control_restores_patience_from_legacy_history():
    from mentra.evaluation.learning_control import initial_learning_control

    history = [
        {'step': 0, 'train': {'loss': 5.0}, 'development': {'loss': 5.0}},
        {'step': 2, 'train': {'loss': 4.0}, 'development': {'loss': 4.0}},
        {'step': 4, 'train': {'loss': 3.0}, 'development': {'loss': 4.1}},
        {'step': 6, 'train': {'loss': 2.0}, 'development': {'loss': 4.2}},
    ]
    control = initial_learning_control(history, None, 0.001)
    assert control['best_step'] == 2
    assert control['patience_count'] == 2


def test_best_checkpoint_tracks_small_improvements_below_patience_min_delta():
    from mentra.evaluation.learning_control import initial_learning_control, update_learning_control

    history = [{'step': 0, 'train': {'loss': 5.0}, 'development': {'loss': 5.0}}]
    control = initial_learning_control(history, None, 0.001)
    history.append({'step': 2, 'train': {'loss': 4.0}, 'development': {'loss': 4.0}})
    control, _, _ = update_learning_control(history, control, step=2, patience=5, min_delta=0.001)
    history.append({'step': 4, 'train': {'loss': 3.9}, 'development': {'loss': 3.9995}})
    control, _, action = update_learning_control(history, control, step=4, patience=5, min_delta=0.001)
    assert control['best_step'] == 4
    assert control['best_development_loss'] == pytest.approx(3.9995)
    assert control['actions'][-1]['best_checkpoint_updated'] is True
    assert control['actions'][-1]['development_improved'] is False
    assert action == 'continue'



def test_t4_preflight_fails_closed_without_cuda(monkeypatch):
    from mentra.training import runtime

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        runtime.preflight_t4()


def test_t4_preflight_rejects_other_gpu_hardware(monkeypatch):
    from mentra.training import runtime

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _index: "NVIDIA RTX 4090")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index: (8, 9))
    with pytest.raises(RuntimeError, match="expected NVIDIA T4"):
        runtime.preflight_t4()
