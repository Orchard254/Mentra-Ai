"""Focused gates for the read-only causal-use test."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import weight_space_causal_use as causal
from mentra.artifacts.language import load, tokenizer_from_state


def test_fixed_position_bars_and_distinct_answer_tokens():
    assert causal.LAYER == 1 and causal.EXAM_FORM == 'F1'
    assert causal.FLIP_BAR == 0.90 and causal.CONTROL_BAR == 0.10
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    assert tok.encode('yes.')[0] != tok.encode('no.')[0]


def test_prompts_keep_query_family_and_change_only_category():
    source = causal.prompt_for('blem', 'reptile', 'animal', 'trained')
    target = causal.prompt_for('blem', 'tree', 'animal', 'trained')
    assert source.startswith('blem is a reptile.') and target.startswith('blem is a tree.')
    assert source.endswith('Is blem in the animal group?')
    assert target.endswith('Is blem in the animal group?')


def test_patch_intervention_reaches_the_answer_logits():
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    model = causal.LanguageModel(causal.LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    source = causal.prompt_for('blem', 'mammal', 'animal', 'trained')
    target = causal.prompt_for('blem', 'tree', 'animal', 'trained')
    vector = causal.capture(model, tok, source)
    before = causal.next_logits(model, tok, target)
    after = causal.next_logits(model, tok, target, vector)
    assert before.shape == after.shape
    assert float((before - after).abs().sum()) > 0


def test_causal_test_cannot_edit_or_train():
    source = Path(causal.__file__).read_text()
    for forbidden in ('torch.save', 'train_contrastive', 'record_decision'):
        assert forbidden not in source
    assert 'register_forward_hook' in source


def test_artifact_write_is_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(causal, 'ROOT', tmp_path)
    first = causal.write_artifact({'stage': 'causal'})
    second = causal.write_artifact({'stage': 'again'})
    assert first != second
    assert json.loads(first.read_text()) == {'stage': 'causal'}
