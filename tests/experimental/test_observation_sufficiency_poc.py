"""Bounds, observation-only inputs, retention and negative controls for POC 88."""
import sys
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[2] / 'experiments'
sys.path.insert(0, str(EXPERIMENTS))
from observation_sufficiency_poc import (generate_raw_streams, run)  # noqa: E402


@pytest.mark.parametrize('seed', [20261113, 20261114, 20261115, 20261116, 20261117])
def test_reuse_pending_and_candidate_validation(seed):
    r = run(seed)
    assert r['foundation_digest_unchanged'] is True
    assert r['join_digest_unchanged'] is True
    assert r['primitive_accuracy_before'] == r['primitive_accuracy_after'] == 1.0
    assert r['existing_join_heldout_accuracy'] == 1.0
    outcomes = r['results']
    assert outcomes['known_operation_unseen_pairs']['decision'] == 'REUSE'
    assert outcomes['known_operation_unseen_pairs']['seen_by_join_training'] == 0
    assert outcomes['known_operation_unseen_pairs']['test_pair_count'] == 30
    assert outcomes['single_anomaly']['decision'] == 'PENDING'
    assert outcomes['single_anomaly']['candidate_trained'] is False
    coherent = outcomes['coherent_unfamiliar']
    expected_accept = (coherent['candidate_train'] >= 0.95
                       and coherent['candidate_validation'] >= 0.95)
    assert (coherent['decision'] == 'VALIDATED_NEW_OPERATOR') == expected_accept
    assert coherent['candidate_train'] >= 0.95
    assert coherent['candidate_test'] >= 0.95
    # Frozen, preregistered threshold: never bypass a failed validation gate.
    if seed == 20261114:
        assert coherent['decision'] == 'PENDING'
        assert coherent['candidate_validation'] == pytest.approx(14 / 15)
    else:
        assert coherent['decision'] == 'VALIDATED_NEW_OPERATOR'
        assert coherent['candidate_validation'] == 1.0
    assert outcomes['incoherent_unfamiliar']['decision'] == 'PENDING'
    assert outcomes['incoherent_unfamiliar']['candidate_validation'] < 0.95
    assert outcomes['coherent_unfamiliar']['train_count'] == 40
    assert outcomes['coherent_unfamiliar']['validation_count'] == 15
    assert outcomes['coherent_unfamiliar']['test_count'] == 15


def test_input_is_observed_pairs_only_and_splits_disjoint():
    streams = generate_raw_streams(20261113)
    assert set(streams) == {'coherent_unfamiliar', 'incoherent_unfamiliar', 'single_anomaly'}
    for name in ('coherent_unfamiliar', 'incoherent_unfamiliar'):
        stream = streams[name]
        for split in ('training', 'validation', 'test'):
            assert all(isinstance(obs, tuple) and len(obs) == 2 for obs in stream[split])
            assert all(len(inp) == len(out) == 2 for inp, out in stream[split])
        train_keys = {inp for inp, _ in stream['training']}
        val_keys = {inp for inp, _ in stream['validation']}
        test_keys = {inp for inp, _ in stream['test']}
        assert not (train_keys & val_keys or val_keys & test_keys or train_keys & test_keys)
        assert (len(train_keys), len(val_keys), len(test_keys)) == (40, 15, 15)
    assert len(streams['single_anomaly']['training']) == 1
    assert not streams['single_anomaly']['validation']
    assert not streams['single_anomaly']['test']
