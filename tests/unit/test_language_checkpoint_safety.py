"""Real V2 model/optimizer recovery, tamper rejection and write failure behavior."""
import copy
import io
import json
from pathlib import Path

import pytest
import torch

from mentra.artifacts import language
from mentra.artifacts.checkpoints import file_sha256


@pytest.fixture
def atomic_states(language_fixture, tmp_path):
    from mentra.training.language import LanguageOptions, train
    docs, tokenizer = language_fixture
    report = train(docs, tokenizer, tmp_path / 'original-run',
                   LanguageOptions(profile='smoke', sequence_length=8, total_steps=4, eval_every=2))
    directory = Path(report['checkpoint']).parent
    return language.load(directory / 'step-00000002.pt'), language.load(directory / 'step-00000004.pt')


@pytest.mark.parametrize('field', ['weight', 'weight_digest', 'shape', 'optimizer', 'schema', 'tokenizer'])
def test_load_rejects_corrupt_native_state(trained_language, tmp_path, field):
    _, _, report = trained_language
    state = copy.deepcopy(language.load(report['checkpoint']))
    if field == 'weight':
        state['model']['blocks.0.up.weight'][0, 0] += 1
    elif field == 'weight_digest':
        state['weights_sha256'] = '0' * 64
    elif field == 'shape':
        state['model']['blocks.0.up.weight'] = torch.zeros(1)
    elif field == 'optimizer':
        identity = next(iter(state['optimizer']['state']))
        state['optimizer']['state'][identity]['exp_avg'] = torch.zeros(1)
    elif field == 'schema':
        del state['cpu_rng']
    else:
        state['tokenizer']['vocab_hex'][4] = 'ff'
    path = tmp_path / 'tampered.pt'
    torch.save(state, path)
    with pytest.raises(ValueError):
        language.load(path)


def test_safe_loading_and_validation_preserve_rng(trained_language, monkeypatch):
    _, _, report = trained_language
    actual_load = torch.load
    observed = []
    def safe_load(*args, **kwargs):
        observed.append(kwargs['weights_only'])
        return actual_load(*args, **kwargs)
    monkeypatch.setattr(torch, 'load', safe_load)
    before = torch.get_rng_state().clone()
    state = language.load(report['checkpoint'])
    model = language.restore_model(state)
    assert observed == [True]
    assert torch.equal(before, torch.get_rng_state())
    assert language.weights_digest(model) == state['weights_sha256']


def test_atomic_failure_preserves_previous_checkpoint_and_pointer(atomic_states, tmp_path, monkeypatch):
    state, later = atomic_states
    first = language.save(state, tmp_path / 'run')
    pointer = first.parent / 'latest.json'
    original = pointer.read_bytes()
    original_hash = file_sha256(first)
    actual_save = torch.save
    def fail_save(value, handle, **kwargs):
        if isinstance(handle, io.BytesIO):
            return actual_save(value, handle, **kwargs)
        handle.write(b'partial checkpoint')
        raise OSError('simulated interrupted tensor write')
    monkeypatch.setattr(torch, 'save', fail_save)
    with pytest.raises(OSError):
        language.save(later, first.parent)
    assert pointer.read_bytes() == original
    assert file_sha256(first) == original_hash
    assert not (first.parent / 'step-00000004.pt').exists()
    assert not list(first.parent.glob('.mentra-*'))
    assert not (first.parent / '.checkpoint-write-lock').exists()


def test_pointer_failure_retains_recoverable_orphan_and_previous_latest(atomic_states, tmp_path, monkeypatch):
    state, later = atomic_states
    first = language.save(state, tmp_path / 'run')
    original = (first.parent / 'latest.json').read_bytes()
    def fail_replace(*args, **kwargs):
        raise OSError('simulated interrupted pointer replacement')
    with monkeypatch.context() as patch:
        patch.setattr(language.os, 'replace', fail_replace)
        with pytest.raises(OSError):
            language.atomic_json({'test': True}, first.parent / 'probe.json')
    assert not list(first.parent.glob('.mentra-json-*'))
    with monkeypatch.context() as patch:
        patch.setattr(language, 'atomic_json', fail_replace)
        with pytest.raises(OSError):
            language.save(later, first.parent)
    assert (first.parent / 'latest.json').read_bytes() == original
    orphan = first.parent / 'step-00000004.pt'
    assert language.load(orphan)['step'] == 4
    assert language.resolve_latest(first.parent) == first
    with pytest.raises(ValueError, match='immutable'):
        language.save(later, first.parent)


def test_latest_rejects_traversal_and_metadata_tampering(trained_language, tmp_path):
    _, _, report = trained_language
    state = language.load(report['checkpoint'])
    saved = language.save(state, tmp_path / 'run')
    pointer = saved.parent / 'latest.json'
    metadata = json.loads(pointer.read_text())
    metadata['checkpoint'] = '../' + saved.name
    pointer.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='escapes'):
        language.resolve_latest(saved.parent)
    metadata['checkpoint'] = saved.name
    metadata['step'] += 1
    pointer.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='metadata'):
        language.resolve_latest(saved.parent)
    assert Path(report['checkpoint']).is_file()


def test_unsupported_pickle_and_truncated_bytes_fail_closed(tmp_path):
    from types import SimpleNamespace
    path = tmp_path / 'unsafe.pt'
    torch.save(SimpleNamespace(schema='mentra-native-v2'), path)
    with pytest.raises(ValueError, match='corrupt'):
        language.load(path)
    path.write_bytes(b'not a checkpoint')
    with pytest.raises(ValueError, match='corrupt'):
        language.load(path)


def test_writer_lock_does_not_publish_over_another_writer(trained_language, tmp_path):
    _, _, report = trained_language
    state = language.load(report['checkpoint'])
    directory = tmp_path / 'locked'
    directory.mkdir()
    (directory / '.checkpoint-write-lock').write_text('existing writer')
    with pytest.raises(FileExistsError):
        language.save(state, directory)
    assert not (directory / 'latest.json').exists()
    assert not list(directory.glob('*.pt'))
