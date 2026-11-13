"""Isolated tests for experimental E91 contextual plan selection."""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments'))

import pytest
from contextual_plan_selection_poc import (
    PLANS, TRAIN, DEV, TEST, OOD, all_pairs_and_splits,
    symbolic_output, run,
)


def test_ordered_composition_is_non_commutative():
    assert symbolic_output('REVERSE_THEN_SHIFT', 'MA') == 'BM'
    assert symbolic_output('SHIFT_THEN_REVERSE', 'MA') == 'AN'
    assert symbolic_output('JOIN', 'MA') == 'MA'
    assert symbolic_output('REVERSE', 'MA') == 'AM'
    assert symbolic_output('SHIFT_FIRST', 'MA') == 'NA'
    assert symbolic_output('PENDING', 'MA') is None


def test_plans_and_train_dev_test_instruction_separation():
    assert set(TRAIN) == set(DEV) == set(TEST) == set(PLANS)
    for phrases in (TRAIN, DEV, TEST):
        assert len({s for examples in phrases.values() for s in examples}) == sum(map(len, phrases.values()))
    a = {p for examples in TRAIN.values() for p in examples}
    b = {p for examples in DEV.values() for p in examples}
    c = {p for examples in TEST.values() for p in examples}
    assert not (a & b or a & c or b & c)
    teach, heldout, router_train, router_dev = all_pairs_and_splits(20261113)
    assert len(heldout) == 30
    assert not set(teach) & set(heldout)
    assert not set(router_train) & set(router_dev)
    assert OOD['unseen_negation_join'] and OOD['unseen_negation_reverse']


@pytest.mark.parametrize('seed', [20261113, 20261114, 20261115, 20261116, 20261117])
def test_frozen_experts_and_measurable_router_performance(seed):
    result = run(seed)
    assert result['old_parameters_unchanged'] is True
    assert result['expert_heldout_scores'] == {'JOIN': 1.0, 'REVERSE': 1.0, 'SHIFT_FIRST': 1.0}
    assert result['train_cases'] == 80
    assert result['dev_cases'] == 19
    assert result['test_cases'] == 720
    assert result['training_action_labels_supplied'] is True
    assert result['limits']['max_plan_length'] == 2
    assert set(result['sequential_router']['by_action']) == set(PLANS)
    for method in ['sequential_router', 'bag_of_words_neural_baseline']:
        assert result[method]['total'] == 720
        assert sum(r['total'] for r in result[method]['by_action'].values()) == 720
        assert 0.0 <= result[method]['accuracy'] <= 1.0
    assert all(len(probes) for probes in result['ood_probes'].values())


def test_known_negative_findings_are_reported_not_erased():
    result = run(20261113)
    # Inadequate generalization is a recorded research finding, not a reason
    # to silently lower the bar or remove the prompts.
    assert result['ood_probes']['unseen_unknown']
    assert any(i['predicted'] != 'PENDING' for i in result['ood_probes']['unseen_unknown'])
    assert any(i['predicted'] != 'JOIN' for i in result['ood_probes']['unseen_negation_join'])
