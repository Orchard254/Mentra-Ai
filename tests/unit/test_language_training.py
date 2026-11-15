from dataclasses import replace

import pytest
import torch

from mentra.artifacts.language import load
from mentra.training.language import LanguageOptions, learning_rate, train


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
    for key in a['model']: assert torch.equal(a['model'][key], b['model'][key])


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
    with pytest.raises(ValueError): LanguageOptions(learning_rate=.01)
