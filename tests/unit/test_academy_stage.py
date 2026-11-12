"""Stage learner: verified parent continuation leaves the parent untouched.

The F2 readiness contract is that a new lesson continues from a *verified,
accepted* parent checkpoint - never from an in-memory model - and that a
rejected or failed child can never mutate the parent's bytes.
"""
import pytest
import torch

from mentra.artifacts.checkpoints import (atomic_torch_save, file_sha256,
                                          load_checkpoint, model_from_checkpoint,
                                          model_weight_sha256,
                                          training_state)
from mentra.data.codes import LESSON_NAME, digest, make_code_lesson
from mentra.training.academy import StageOptions, train_stage


def _tiny_lesson():
    return make_code_lesson()


def _tiny_run(seed, mode='trained', max_steps=4, output=None):
    lesson = _tiny_lesson()
    options = StageOptions(seed=seed, max_steps=max_steps, batch_size=8,
                           learning_rate=0.001, check_interval=2, mode=mode)
    return train_stage(lesson, options)


def _write_parent(run, path, **foundation_overrides):
    checkpoint = training_state(
        model=run.model, optimizer=run.optimizer,
        step=run.training['optimizer_steps_applied'],
        data={'taught_sha256': digest(run.taught)},
        training={'kind': 'unit-test-parent'},
        best_val_loss=run.training.get('selected_validation_loss'))
    foundation = {'lesson': LESSON_NAME, 'arm': 'trained', 'student_seed': 1,
                  'development_pass': True, 'officially_accepted': False,
                  'initial_weights_sha256': run.training['initial_weights_sha256'],
                  'final_weights_sha256': run.training['final_weights_sha256'],
                  'parent_sha256': None}
    foundation.update(foundation_overrides)
    checkpoint['foundation'] = foundation
    atomic_torch_save(checkpoint, path)
    return path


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


def test_parent_continuation_loads_an_independent_child_and_spares_the_parent(tmp_path):
    child_of = _tiny_run(303, max_steps=2)
    parent_path = _write_parent(child_of, tmp_path / 'parent.pt')
    parent_digest = file_sha256(parent_path)
    before = file_sha256(parent_path)

    lesson = _tiny_lesson()
    options = StageOptions(seed=404, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    child = train_stage(lesson, options, parent=parent_path)

    assert child.training['parent_weights_sha256'] == child_of.training['final_weights_sha256']
    assert child.training['initial_weights_sha256'] == child_of.training['final_weights_sha256']
    assert child.training['parent_checkpoint_sha256'] == before
    assert child.training['parent_officially_accepted'] is False
    # The child is a new object; training it must not rewrite the parent file.
    assert file_sha256(parent_path) == parent_digest
    # The child's starting weights equal the parent's final weights.
    parent_checkpoint = load_checkpoint(parent_path)
    assert child.training['initial_weights_sha256'] == model_weight_sha256(
        model_from_checkpoint(parent_checkpoint, torch.device('cpu')))


def test_tampered_parent_fingerprint_is_rejected_before_training(tmp_path):
    child_of = _tiny_run(505, max_steps=2)
    parent_path = _write_parent(child_of, tmp_path / 'parent.pt',
                                final_weights_sha256='0' * 64)
    before = file_sha256(parent_path)
    lesson = _tiny_lesson()
    options = StageOptions(seed=606, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    with pytest.raises(ValueError, match='fingerprint mismatch'):
        train_stage(lesson, options, parent=parent_path)
    assert file_sha256(parent_path) == before


def test_missing_parent_fingerprint_is_rejected(tmp_path):
    child_of = _tiny_run(707, max_steps=2)
    parent_path = _write_parent(child_of, tmp_path / 'parent.pt')
    checkpoint = load_checkpoint(parent_path)
    del checkpoint['foundation']['final_weights_sha256']
    atomic_torch_save(checkpoint, parent_path)
    before = file_sha256(parent_path)
    lesson = _tiny_lesson()
    options = StageOptions(seed=808, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    with pytest.raises(ValueError, match='final_weights_sha256'):
        train_stage(lesson, options, parent=parent_path)
    assert file_sha256(parent_path) == before


def test_config_mismatch_is_rejected_before_training(tmp_path):
    child_of = _tiny_run(909, max_steps=2)
    parent_path = _write_parent(child_of, tmp_path / 'parent.pt')
    before = file_sha256(parent_path)
    lesson = _tiny_lesson()
    options = StageOptions(seed=101, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained', d_model=32)
    with pytest.raises(ValueError, match='config mismatch'):
        train_stage(lesson, options, parent=parent_path)
    assert file_sha256(parent_path) == before


def test_a_live_model_object_is_rejected_as_a_parent():
    run = _tiny_run(111, max_steps=2)
    lesson = _tiny_lesson()
    options = StageOptions(seed=112, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')
    with pytest.raises(TypeError, match='path to a verified checkpoint'):
        train_stage(lesson, options, parent=(run.model, {'final_weights_sha256': 'x'}))


def test_a_failed_child_leaves_the_parent_checkpoint_untouched(tmp_path, monkeypatch):
    child_of = _tiny_run(131, max_steps=2)
    parent_path = _write_parent(child_of, tmp_path / 'parent.pt')
    before = file_sha256(parent_path)
    lesson = _tiny_lesson()
    options = StageOptions(seed=132, max_steps=2, batch_size=8, learning_rate=0.001,
                           check_interval=2, mode='trained')

    def boom(self, *args, **kwargs):
        raise RuntimeError('injected optimizer failure')

    monkeypatch.setattr(torch.optim.AdamW, 'step', boom)
    with pytest.raises(RuntimeError, match='injected optimizer failure'):
        train_stage(lesson, options, parent=parent_path)
    assert file_sha256(parent_path) == before
