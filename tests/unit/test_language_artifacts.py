import pytest
import torch

from mentra.artifacts.language import load, resolve_latest, restore_model, tokenizer_from_state


def test_checkpoint_integrity_and_latest(trained_language):
    _, tokenizer, report = trained_language
    path = report['checkpoint']
    state = load(path)
    assert tokenizer_from_state(state) == tokenizer
    assert restore_model(state).cfg.profile == 'smoke'
    from pathlib import Path
    assert resolve_latest(Path(path).parent) == Path(report['resume_checkpoint'])
    with pytest.raises(ValueError, match='file hash'):
        load(path, expected_sha256='bad')


def test_v1_and_tampered_tokenizer_are_rejected(trained_language, tmp_path):
    _, _, report = trained_language
    state = load(report['checkpoint'])
    state['schema'] = 'mentra-native-v1'
    p = tmp_path / 'wrong.pt'
    torch.save(state, p)
    with pytest.raises(ValueError): load(p)
    state['schema'] = 'mentra-native-v2'
    state['tokenizer_sha256'] = 'bad'
    torch.save(state, p)
    with pytest.raises(ValueError): load(p)
