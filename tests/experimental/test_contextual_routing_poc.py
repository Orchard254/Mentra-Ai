"""Reproducibility gates for E90 frozen-expert neural contextual routing."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments'))
from contextual_routing_poc import (  # noqa: E402
    TRAIN_JOIN, TRAIN_REVERSE, DEV_JOIN, DEV_REVERSE, TEST_JOIN, TEST_REVERSE,
    all_pairs_and_splits, run,
)


def test_disjoint_pairs_and_instruction_templates():
    teach, withheld, route_train, route_dev = all_pairs_and_splits(20261113)
    assert len(teach) == 70 and len(withheld) == 30
    assert len(route_train) == 50 and len(route_dev) == 10
    assert 'MA' in withheld and 'AM' in withheld
    assert set(teach).isdisjoint(withheld)
    assert set(route_train).isdisjoint(route_dev)
    assert set(route_train).isdisjoint(withheld)
    assert set(route_dev).isdisjoint(withheld)
    assert set(TRAIN_JOIN).isdisjoint(TEST_JOIN)
    assert set(TRAIN_REVERSE).isdisjoint(TEST_REVERSE)
    assert set(DEV_JOIN + DEV_REVERSE).isdisjoint(TRAIN_JOIN + TRAIN_REVERSE + TEST_JOIN + TEST_REVERSE)


@pytest.mark.parametrize('seed', [20261113, 20261114, 20261115, 20261116, 20261117])
def test_frozen_experts_are_contextually_routed_without_route_labels(seed):
    r = run(seed)
    assert r['expert_tensors_unchanged'] is True
    assert r['old_expert_before']['join_test_accuracy'] == 1.0
    assert r['old_expert_before']['reverse_test_accuracy'] == 1.0
    assert r['train']['output_accuracy'] >= 0.95
    assert r['development_unseen_prompts']['output_accuracy'] >= 0.95
    assert r['heldout_expert_and_router_pairs_unseen_prompts']['cases'] == 240
    assert r['heldout_expert_and_router_pairs_unseen_prompts']['output_accuracy'] >= 0.95
    assert r['heldout_expert_and_router_pairs_unseen_prompts']['routing_accuracy'] >= 0.95
    assert r['router_training'] == 'gold output sequences only; no expert-choice labels'
    cases = {i['context']: i for i in r['examples'] if i['input'] == 'MA'}
    assert cases['join symbols']['selected'] == 'JOIN'
    assert cases['join symbols']['predicted'] == 'MA'
    assert cases['flip letters']['selected'] == 'REVERSE'
    assert cases['flip letters']['predicted'] == 'AM'
    assert r['unknown_or_conflicting_prompts']['<empty>']['decision'] == 'PENDING'


def test_result_does_not_claim_language_understanding():
    r = run(20261113)
    assert any('semantics NOT learned' in v for v in r['limitations'])
    assert any('ambiguous' in v.lower() or 'unsupported' in v.lower() for v in r['limitations'])
