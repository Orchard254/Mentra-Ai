"""Integrity tests for preregistered V0.16 optimizer/schedule calibration."""
from collections import Counter
import json
from pathlib import Path

import pytest

from mentra.optimization_pilot_v016 import (
    ARMS, BLOCKED, SPACED, batch_fingerprint, batch_plan,
    prepare_batches, protocol, verify_protocol, STEPS,
)


def test_identical_category_counts_and_update_budgets():
    assert len(BLOCKED) == len(SPACED) == 20
    assert Counter(BLOCKED) == Counter(SPACED)
    assert all(len(batch_plan(spec['schedule'])) == STEPS for spec in ARMS.values())
    assert len(ARMS) == 3


def test_identical_training_batch_multisets():
    assert Counter(batch_plan('blocked')) == Counter(batch_plan('spaced'))
    assert set(batch_plan('blocked')) == set(batch_plan('spaced'))
    assert batch_plan('blocked') != batch_plan('spaced')


def test_batch_plan_rejects_unregistered_schedule():
    with pytest.raises(ValueError):
        batch_plan('shuffle')


def test_protocol_can_be_frozen_and_has_no_independent_test_access():
    saved = protocol()
    assert saved['independent_final_test_access'] is False
    assert saved['training_updates_per_arm'] == 40
    assert saved['source_dataset'].startswith('V0.14 pilot seed 1410')
    assert saved['comparison']['spaced_clip025']['clip_norm'] == 0.25
    verify_protocol(json.loads(json.dumps(saved)))


def test_frozen_protocol_rejects_changes():
    saved = protocol()
    saved['learning_rate'] = 0.01
    with pytest.raises(ValueError):
        verify_protocol(saved)


def test_batches_precomputed_with_training_only_and_no_missing_old_roles():
    batches, metadata = prepare_batches()
    assert len(batches) == 40
    assert set(batches) == set(batch_plan('blocked'))
    for role in ('first_who', 'last_who', 'first_action', 'last_action'):
        assert metadata['rehearsal_role_coverage']['order'][role] == 1
        assert metadata['rehearsal_role_coverage']['new'][role] == 96
    for cat in ('qa', 'grammar'):
        assert metadata['rehearsal_role_coverage'][cat] == {'who': 2, 'action': 2}
    assert metadata['batch_totals'] == dict(Counter(BLOCKED * 2))
    assert all(x.shape == y.shape and x.shape[0] == 16 for x, y in batches.values())


def test_batch_fingerprints_are_deterministic():
    first, details = prepare_batches()
    second, same_details = prepare_batches()
    assert details['batch_sha256'] == same_details['batch_sha256']
    assert all(batch_fingerprint(first[key]) == batch_fingerprint(second[key])
               for key in first)


def test_frozen_file_matches_generator():
    local = Path('BENCHMARK_V0.16_DIAGNOSTIC_PROTOCOL.json')
    assert local.is_file()
    verify_protocol(json.loads(local.read_text()))
