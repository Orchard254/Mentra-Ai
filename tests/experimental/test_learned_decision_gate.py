"""Experiment 89: reproducible evaluation guards, not a breakthrough certificate."""
from __future__ import annotations
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments'))
from learned_decision_gate import (CLASSES, TRAIN_OPS, UNSEEN_OPS,
    fixed_splits, make_episodes, encode_observation, run)


def test_holdout_pairs_disjoint():
    train, val, test = fixed_splits(20261113)
    assert len(train) == 60 and len(val) == len(test) == 15
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    assert set(TRAIN_OPS).isdisjoint(UNSEEN_OPS)


def test_observation_features_are_not_decision_labels():
    pred = {"MA": "MA"}
    out = encode_observation("MA", "AM", pred)
    assert out.ndim == 1
    assert len(out) == 66
    assert out[-2:].tolist() == [0.0, 0.0]
    samples = make_episodes(19, ["MA", "CO", "OW", "BR", "RO", "WN", "NC", "AM", "MN", "NO", "OP", "PR", "AC", "DB", "WR"], TRAIN_OPS, 30)
    assert {ep.label for ep in samples} == set(CLASSES)
    assert all(1 <= len(ep.observations) <= 14 for ep in samples)
    assert all(isinstance(x, str) and isinstance(y, str) for ep in samples for x, y in ep.observations)


@pytest.mark.parametrize('seed', [20261113, 20261114, 20261115])
def test_learned_gate_evaluated_with_unchanged_foundations(seed):
    result = run(seed)
    assert result['foundation_weights_unchanged'] is True
    assert result['join_weights_unchanged'] is True
    assert result['join_heldout_accuracy'] == 1.0
    assert result['train_episodes'] == 2400
    assert result['validation_episodes'] == 360
    assert result['test_episodes_per_split'] == 600
    assert result['gate_actions_executed'] is False
    assert result['test_seen_family_unseen_pairs']['accuracy'] >= 0.95
    assert result['test_unseen_family_unseen_pairs']['per_class']['REUSE'] >= 0.95
    assert result['test_unseen_family_unseen_pairs']['per_class']['PENDING'] >= 0.90
    # Failures on new families are expected *reported outcomes*, not a pass.
    assert 0 <= result['test_unseen_family_unseen_pairs']['per_class']['LEARN'] <= 1
    assert result['test_unseen_family_unseen_pairs']['accuracy'] < 0.95
