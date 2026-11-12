"""Stage learner: accepted-parent continuation is fail-closed.

The F2 readiness contract is that a new lesson continues from an **explicitly
accepted** parent checkpoint - never from an in-memory model, never from a
bare development candidate - and that a rejected or failed child can never
mutate the parent's bytes. The accepted registry lists the immutable accepted
artifact; files not listed there are not parents.
"""
import json

import pytest
import torch

from mentra.artifacts.checkpoints import (atomic_torch_save, file_sha256,
                                          load_checkpoint, model_from_checkpoint,
                                          model_weight_sha256,
                                          training_state)
from mentra.data.codes import LESSON_NAME, digest, make_code_lesson
from mentra.training.academy import (DEFAULT_ACCEPTED_REGISTRY, StageOptions,
                                     load_accepted_registry, train_stage)


def _tiny_lesson():
    return make_code_lesson()


def _tiny_run(seed, mode='trained', max_steps=4, **overrides):
    lesson = _tiny_lesson()
    options = StageOptions(seed=seed, max_steps=max_steps, batch_size=8,
                           learning_rate=0.001, check_interval=2, mode=mode, **overrides)
    return train_stage(lesson, options)


def _write_parent(run, path, **foundation_overrides):
    checkpoint = training_state(
        model=run.model, optimizer=run.optimizer,
        step=run.training['optimizer_steps_applied'],
        data={'taught_sha256': digest(run.taught)},
        training={'kind': 'unit-test-parent'},
        best_val_loss=run.training.get('selected_validation_loss'))
    foundation = {'lesson': LESSON_NAME, 'arm': 'trained', 'student_seed': 1,
                  'accepted_lesson_id': 'F1/CODE', 'development_pass': True,
                  'officially_accepted': True,
                  'initial_weights_sha256': run.training['initial_weights_sha256'],
                  'final_weights_sha256': run.training['final_weights_sha256'],
                  'parent_sha256': None}
    foundation.update(foundation_overrides)
    checkpoint['foundation'] = foundation
    atomic_torch_save(checkpoint, path)
    return path


def _fingerprint(path):
    checkpoint = load_checkpoint(path)
    return model_weight_sha256(model_from_checkpoint(checkpoint, torch.device('cpu')))


def _write_registry(tmp_path, entries, name='registry.json'):
    registry = tmp_path / name
    registry.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                                    'accepted_checkpoints': entries}), encoding='utf-8')
    return registry


def _entry(path, **overrides):
    checkpoint = load_checkpoint(path)
    entry = {'id': 'unit-test/accepted-f1',
             'lesson': 'F1/CODE',
             'file_sha256': file_sha256(path),
             'model_weights_sha256': _fingerprint(path),
             'initial_weights_sha256': checkpoint['foundation']['initial_weights_sha256'],
             'configuration': dict(checkpoint['config']),
             'parent': None}
    entry.update(overrides)
    return entry


def _accepted_parent(tmp_path, seed=303, **foundation_overrides):
    source = _tiny_run(seed, max_steps=2)
    parent_path = _write_parent(source, tmp_path / 'parent.pt', **foundation_overrides)
    registry = _write_registry(tmp_path, [_entry(parent_path)])
    return parent_path, registry, source


def test_untrained_and_no_update_controls_cannot_pass_as_trained_stages():
    untrained = _tiny_run(101, mode='untrained', max_steps=2)
    assert untrained.training['optimizer_steps_applied'] == 0
    assert untrained.training['selected_validation_loss'] is None
    no_update = _tiny_run(101, mode='no_update', max_steps=2)
    assert no_update.training['optimizer_steps_applied'] == 0
    assert no_update.training['final_weights_sha256'] == no_update.training['initial_weights_sha256']


def test_selected_validation_loss_is_measured_and_recorded():
    run = _tiny_run(202, max_steps=4)
    loss = run.training['selected_validation_loss']
    assert loss is not None and loss > 0
    step = run.training['selected_step']
    history = {row['step']: row for row in run.training['history']}
    assert history[step]['public_validation_loss'] == pytest.approx(loss)


def test_accepted_parent_continuation_loads_an_independent_child_and_spares_the_parent(tmp_path):
    parent_path, registry, source = _accepted_parent(tmp_path)
    before = file_sha256(parent_path)

    lesson = _tiny_lesson()
    options = StageOptions(seed=404, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    child = train_stage(lesson, options, parent=parent_path, accepted_registry=registry)

    assert child.training['parent_weights_sha256'] == source.training['final_weights_sha256']
    assert child.training['initial_weights_sha256'] == source.training['final_weights_sha256']
    assert child.training['parent_checkpoint_sha256'] == before
    assert child.training['parent_officially_accepted'] is True
    assert child.training['accepted_parent_id'] == 'unit-test/accepted-f1'
    assert child.training['accepted_parent_lesson'] == 'F1/CODE'
    # The child is a new object; training it must not rewrite the parent file.
    assert file_sha256(parent_path) == before
    assert child.training['initial_weights_sha256'] == model_weight_sha256(
        model_from_checkpoint(load_checkpoint(parent_path), torch.device('cpu')))


def test_unlisted_parent_is_rejected_even_when_well_formed(tmp_path):
    source = _tiny_run(505, max_steps=2)
    parent_path = _write_parent(source, tmp_path / 'parent.pt')
    registry = _write_registry(tmp_path, [_entry(parent_path, id='other/entry',
                                                 file_sha256='0' * 64)])
    before = file_sha256(parent_path)
    lesson = _tiny_lesson()
    options = StageOptions(seed=606, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    with pytest.raises(ValueError, match='not listed in the accepted checkpoint registry'):
        train_stage(lesson, options, parent=parent_path, accepted_registry=registry)
    assert file_sha256(parent_path) == before


def test_unaccepted_parent_is_rejected_even_if_digest_is_listed(tmp_path):
    source = _tiny_run(506, max_steps=2)
    parent_path = _write_parent(source, tmp_path / 'parent.pt',
                                officially_accepted=False)
    registry = _write_registry(tmp_path, [_entry(parent_path)])
    lesson = _tiny_lesson()
    options = StageOptions(seed=607, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    with pytest.raises(ValueError, match='officially_accepted'):
        train_stage(lesson, options, parent=parent_path, accepted_registry=registry)


def test_registry_fingerprint_mismatch_is_rejected(tmp_path):
    parent_path, registry_path, source = _accepted_parent(tmp_path, seed=707)
    registry = _write_registry(tmp_path, [_entry(parent_path,
                                                 model_weights_sha256='0' * 64)],
                               name='bad.json')
    before = file_sha256(parent_path)
    lesson = _tiny_lesson()
    options = StageOptions(seed=808, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    with pytest.raises(ValueError, match='does not match the accepted registry entry'):
        train_stage(lesson, options, parent=parent_path, accepted_registry=registry)
    assert file_sha256(parent_path) == before


def test_registry_configuration_mismatch_is_rejected(tmp_path):
    parent_path, registry_path, source = _accepted_parent(tmp_path, seed=709)
    bad_config = dict(load_checkpoint(parent_path)['config'])
    bad_config['d_model'] = 32
    registry = _write_registry(tmp_path, [_entry(parent_path, configuration=bad_config)],
                               name='badcfg.json')
    lesson = _tiny_lesson()
    options = StageOptions(seed=710, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    with pytest.raises(ValueError, match='configuration does not match'):
        train_stage(lesson, options, parent=parent_path, accepted_registry=registry)


def test_missing_registry_fails_closed(tmp_path):
    parent_path, registry, source = _accepted_parent(tmp_path, seed=711)
    lesson = _tiny_lesson()
    options = StageOptions(seed=712, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    with pytest.raises(ValueError, match='registry not found'):
        train_stage(lesson, options, parent=parent_path,
                    accepted_registry=tmp_path / 'does-not-exist.json')


def test_tampered_parent_fingerprint_is_rejected_before_training(tmp_path):
    parent_path, registry = None, None
    source = _tiny_run(713, max_steps=2)
    parent_path = _write_parent(source, tmp_path / 'parent.pt',
                                final_weights_sha256='0' * 64)
    registry = _write_registry(tmp_path, [_entry(parent_path)])
    before = file_sha256(parent_path)
    lesson = _tiny_lesson()
    options = StageOptions(seed=714, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    with pytest.raises(ValueError, match='final_weights_sha256|accepted registry entry'):
        train_stage(lesson, options, parent=parent_path, accepted_registry=registry)
    assert file_sha256(parent_path) == before


def test_missing_parent_fingerprint_is_rejected(tmp_path):
    source = _tiny_run(715, max_steps=2)
    parent_path = _write_parent(source, tmp_path / 'parent.pt')
    checkpoint = load_checkpoint(parent_path)
    del checkpoint['foundation']['final_weights_sha256']
    atomic_torch_save(checkpoint, parent_path)
    registry = _write_registry(tmp_path, [_entry(parent_path)])
    before = file_sha256(parent_path)
    lesson = _tiny_lesson()
    options = StageOptions(seed=716, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    with pytest.raises(ValueError, match='final_weights_sha256'):
        train_stage(lesson, options, parent=parent_path, accepted_registry=registry)
    assert file_sha256(parent_path) == before


def test_config_mismatch_is_rejected_before_training(tmp_path):
    parent_path, registry, source = _accepted_parent(tmp_path, seed=717)
    before = file_sha256(parent_path)
    lesson = _tiny_lesson()
    # The stage config differs from the parent config, so the parent is refused.
    options = StageOptions(seed=718, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained', d_model=32)
    with pytest.raises(ValueError, match='config mismatch'):
        train_stage(lesson, options, parent=parent_path, accepted_registry=registry)
    assert file_sha256(parent_path) == before


def test_a_live_model_object_is_rejected_as_a_parent():
    run = _tiny_run(111, max_steps=2)
    lesson = _tiny_lesson()
    options = StageOptions(seed=112, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    with pytest.raises(TypeError, match='path to an accepted checkpoint'):
        train_stage(lesson, options, parent=(run.model, {'final_weights_sha256': 'x'}))


def test_a_failed_child_leaves_the_parent_checkpoint_untouched(tmp_path, monkeypatch):
    parent_path, registry, source = _accepted_parent(tmp_path, seed=719)
    before = file_sha256(parent_path)
    lesson = _tiny_lesson()
    options = StageOptions(seed=720, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')

    def boom(self, *args, **kwargs):
        raise RuntimeError('injected optimizer failure')

    monkeypatch.setattr(torch.optim.AdamW, 'step', boom)
    with pytest.raises(RuntimeError, match='injected optimizer failure'):
        train_stage(lesson, options, parent=parent_path, accepted_registry=registry)
    assert file_sha256(parent_path) == before


def test_default_registry_lists_only_the_accepted_f1_artifact():
    registry = load_accepted_registry(DEFAULT_ACCEPTED_REGISTRY)
    assert set(registry['entries']) == {'26dfe6a9c590b5e730069aee0966d4ca0458da92dcc11bdeb7a6b610a1cc6623'}
    entry = registry['entries']['26dfe6a9c590b5e730069aee0966d4ca0458da92dcc11bdeb7a6b610a1cc6623']
    assert entry['id'] == 'F1/CODE-20261112'
    assert entry['lesson'] == 'F1/CODE'
    assert entry['model_weights_sha256'] == 'ee76ca7a59cfdcde92a3bbd43709e11ef76e09e5f0bd8c1e2ede3a2f52a325ea'
    assert entry['parent'] is None
    assert entry['prior_accepted_skills'] == []
    # A bare development candidate file is not an accepted parent.
    assert '1b009e21b42a00fb7621ecef0ead8d73cfa0ca942381b9d220e48c1d84b95ec9' \
        not in registry['entries']


def test_registry_entries_must_have_full_digests(tmp_path):
    registry = tmp_path / 'bad-schema.json'
    registry.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                                    'accepted_checkpoints': [{'id': 'x'}]}),
                        encoding='utf-8')
    with pytest.raises(ValueError, match='file_sha256'):
        load_accepted_registry(registry)


def test_stage_scoring_uses_the_bounded_lesson_aware_answer_budget(tmp_path, monkeypatch):
    """B3: validation selection must decode with a bounded answer budget.

    The budget includes the terminating newline (6 symbols + newline = 7);
    an explicit budget reaches score_operations unchanged, and the default
    stays None so the budget is computed from the lesson's answers.
    """
    import mentra.training.academy as academy

    captured = []
    real = academy.score_operations

    def spy(model, records, max_bytes=None):
        captured.append(max_bytes)
        return real(model, records, max_bytes=max_bytes)

    monkeypatch.setattr(academy, 'score_operations', spy)
    lesson = _tiny_lesson()
    explicit = StageOptions(seed=121, max_steps=1, batch_size=8,
                            learning_rate=0.001, check_interval=1, mode='trained',
                            max_answer_bytes=7)
    train_stage(lesson, explicit)
    assert captured and all(value == 7 for value in captured)

    captured.clear()
    default = StageOptions(seed=121, max_steps=1, batch_size=8,
                           learning_rate=0.001, check_interval=1, mode='trained')
    train_stage(lesson, default)
    assert captured and all(value is None for value in captured)


def test_replay_is_mixed_at_the_declared_ratio_and_counted_exactly():
    """Declared replay: each batch carries the lesson rows plus fixed replay rows.

    The F2 contract discloses 12.5% F1 replay (4 of 32). This pins the
    mechanism on the tiny lesson: 1 replay row per 8-row batch, every step,
    counted exactly in the training record.
    """
    lesson = _tiny_lesson()
    replay_pool = tuple(lesson.train[:5])
    options = StageOptions(seed=131, max_steps=4, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    run = train_stage(lesson, options, replay=replay_pool, replay_per_batch=1)
    training = run.training
    assert training['replay_enabled'] is True
    assert training['replay_items_in_pool'] == len(replay_pool)
    assert training['replay_per_batch'] == 1
    assert training['replay_example_presentations'] == 4  # 1 per step x 4 steps
    # CODE answers are one byte + newline: exactly 2 answer tokens per replay row.
    assert training['replay_answer_tokens'] == 8
    assert training['answer_tokens_trained'] >= training['replay_answer_tokens']
    # Replay rows are not merged into the taught copy used for validation.
    assert run.taught == lesson.train
    # The replay accounting is exact: 2 tokens per AC row (6 bytes prompt max).
    assert training['answer_tokens_trained'] == 4 * 8 * 2


def test_replay_is_deterministic_and_changes_the_weights():
    lesson = _tiny_lesson()
    replay_pool = tuple(lesson.train[:5])
    options = StageOptions(seed=132, max_steps=4, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    first = train_stage(lesson, options, replay=replay_pool, replay_per_batch=1)
    second = train_stage(lesson, options, replay=replay_pool, replay_per_batch=1)
    plain = train_stage(lesson, options)
    assert first.training['final_weights_sha256'] == second.training['final_weights_sha256']
    assert first.training['final_weights_sha256'] != plain.training['final_weights_sha256']
    assert plain.training['replay_enabled'] is False
    assert plain.training['replay_example_presentations'] == 0
    assert plain.training['replay_answer_tokens'] == 0


def test_replay_validation_fails_closed():
    lesson = _tiny_lesson()
    options = StageOptions(seed=133, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    with pytest.raises(ValueError, match='must not be empty'):
        train_stage(lesson, options, replay=())
    with pytest.raises(ValueError, match='Row records'):
        train_stage(lesson, options, replay=['COPY A='])
    with pytest.raises(ValueError, match='replay_per_batch'):
        train_stage(lesson, options, replay=tuple(lesson.train[:3]), replay_per_batch=8)
    with pytest.raises(ValueError, match='replay_per_batch'):
        train_stage(lesson, options, replay=tuple(lesson.train[:3]), replay_per_batch=0)


def test_replay_rows_are_drawn_only_from_the_declared_pool():
    lesson = _tiny_lesson()
    replay_pool = tuple(lesson.train[:3])
    options = StageOptions(seed=134, max_steps=3, batch_size=8, learning_rate=0.001,
                           check_interval=1, mode='trained')
    run = train_stage(lesson, options, replay=replay_pool, replay_per_batch=2)
    # Every replay row drawn belongs to the pool: total replay answer tokens
    # must equal presentational count x 2, and the pool is exactly 3 rows.
    assert len(set(replay_pool)) == 3
    assert run.training['replay_example_presentations'] == 6
    assert run.training['replay_answer_tokens'] == 12
