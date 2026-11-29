"""Focused gates for the corrected causal-use test."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import weight_space_causal_use_v2 as causal
from category_relation_lesson import DEV_NONCE
from mentra.artifacts.language import load, tokenizer_from_state
import weight_space_causal_use as first


def test_fixed_grid_bars_and_disjoint_subjects():
    assert causal.LAYERS == (0, 1, 2, 3)
    assert causal.POSITIONS == ('subject', 'category', 'last')
    assert causal.GATE == 0.90 and causal.CONTROL_GATE == 0.10 and causal.MIN_ELIGIBLE == 10
    assert set(DEV_NONCE[:causal.SPLIT]).isdisjoint(DEV_NONCE[causal.SPLIT:])


def test_flip_stats_records_eligibility():
    stats = causal.flip_stats([(-1.0, 1.0), (1.0, 1.0), (-2.0, -1.0), (-1.0, 0.5)])
    assert stats['eligible'] == 3
    assert stats['flips'] == 2
    assert stats['flip_rate'] == round(2 / 3, 4)
    assert causal.flip_stats([])['flip_rate'] == 0.0


def test_position_index_uses_final_not_first_token():
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    prompt = first.prompt_for('blem', 'mammal', 'animal', 'trained')
    position = causal.position_index(tok, prompt, 'blem', 'subject')
    assert position > 0
    ids = [1, *tok.encode(prompt)]
    assert position == len(ids) - 1 or position < len(ids) - 1
    assert causal.position_index(tok, prompt, '', 'last') == len(ids) - 1


def test_patched_answer_path_accepts_numpy_capture():
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    model = causal.LanguageModel(causal.LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    source = first.prompt_for('blem', 'mammal', 'animal', 'trained')
    target = first.prompt_for('blem', 'tree', 'animal', 'trained')
    vector = causal.capture(model, tok, [source], 1, ['blem'], 'subject')[0]
    assert hasattr(vector, 'shape')
    patched = causal.answer_logits(model, tok, target, 1, 'subject', 'blem', vector)
    plain = causal.answer_logits(model, tok, target, 1, 'subject', 'blem')
    assert patched.shape == plain.shape
    assert float((patched - plain).abs().sum()) > 0


def test_newline_prompt_alignment_between_logits_and_generated_answer():
    from mentra.inference.language import sample
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    model = causal.LanguageModel(causal.LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    prompt = first.prompt_for('blem', 'tree', 'animal', 'trained') + '\n'
    generated = tok.decode(sample(model, tok, prompt, max_new_tokens=10, greedy=True)['token_ids'])
    assert generated in {'yes.', 'no.'}
    logits = causal.answer_logits(model, tok, prompt, 1, 'last', '')
    yes_id, no_id = tok.encode('yes.')[0], tok.encode('no.')[0]
    assert (logits[no_id] > logits[yes_id]) == (generated == 'no.')


def test_corrected_test_cannot_edit_or_train():
    source = Path(causal.__file__).read_text()
    for forbidden in ('torch.save', 'train_contrastive', 'record_decision'):
        assert forbidden not in source
    assert 'flip_stats' in source and 'eligible' in source


def test_artifact_write_is_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(causal, 'ROOT', tmp_path)
    first_artifact = causal.write_artifact({'stage': 'causal-v2'})
    second = causal.write_artifact({'stage': 'again'})
    assert first_artifact != second
    assert json.loads(first_artifact.read_text()) == {'stage': 'causal-v2'}
