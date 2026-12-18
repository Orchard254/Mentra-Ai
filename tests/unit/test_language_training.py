from dataclasses import replace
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
    assert a['tokens'] == b['tokens'] == 384
    assert torch.equal(a['sampler_rng'], b['sampler_rng'])
    assert a['loss_history'] == b['loss_history']
    assert a['loss_history'][-1]['train']['loss'] < a['loss_history'][0]['train']['loss']
    assert a['loss_history'][-1]['development']['tokens'] > 0
    for key in a['model']:
        assert torch.equal(a['model'][key], b['model'][key])


def test_recovery_rejects_protocol_tokenizer_and_data_changes(trained_language, tmp_path):
    docs, tokenizer, report = trained_language
    opts = LanguageOptions(profile='smoke', sequence_length=16, total_steps=4, eval_every=4)
    with pytest.raises(ValueError, match='mismatch'):
        train(docs, tokenizer, tmp_path / 'mismatch', replace(opts, total_steps=5), resume_from=report['checkpoint'])
    docs = [dict(d) for d in docs]
    next(d for d in docs if d['stage'] == 'letters')['provenance'] += ' modified'
    with pytest.raises(ValueError, match='mismatch'):
        train(docs, tokenizer, tmp_path / 'mismatch-data', opts, resume_from=report['checkpoint'])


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
    assert state['step'] == 2
    assert [item['source_ids'] for item in state['instructional_updates']] == [[first_id], [second_id]]
    assert state['instructional_updates'][1]['sequence'] == 2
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


def test_invalid_device_is_rejected():
    with pytest.raises(ValueError, match='device'):
        LanguageOptions(device='tpu')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA runtime unavailable')
def test_cuda_training_and_device_aware_public_evaluation(language_fixture, tmp_path):
    from mentra.artifacts.language import restore_model
    from mentra.inference.language import sample

    docs, tokenizer = language_fixture
    options = LanguageOptions(
        profile='smoke', sequence_length=16, total_steps=2, eval_every=1,
        device='cuda',
    )
    report = train(docs, tokenizer, tmp_path / 'cuda-run', options)
    state = load(report['checkpoint'])
    assert state['hardware']['device'] == 'cuda'
    assert report['loss_history'][-1]['development']['tokens'] > 0
    model = restore_model(state).cuda()
    sample_result = sample(model, tokenizer, 'A', max_new_tokens=2)
    assert sample_result['source'] == 'unedited native V2 model output'


def test_sequence_length_cannot_exceed_student_context():
    with pytest.raises(ValueError, match='sequence length'):
        LanguageOptions(profile='foundation', sequence_length=513)
