"""E92: no leakage, frozen experts, non-empty negative tests, honest gates."""
from __future__ import annotations
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments'))
from intent_guard_poc import (ADDITIONAL_TRAIN, GUARD_DEV, GUARD_TEST,
                              assert_disjoint, run)
from contextual_plan_selection_poc import PLANS


def test_training_labels_and_no_exact_prompt_overlap():
    assert_disjoint()
    assert set(ADDITIONAL_TRAIN) == set(PLANS)
    assert set(GUARD_DEV) == set(PLANS)
    assert {'negation_join','negation_reverse','negation_shift',
            'conflicting','semantic','unrelated','unsupported_plan'} == set(GUARD_TEST)
    assert all(len(phrases)==5 for _,phrases in GUARD_TEST.values())


def test_negative_controls_are_never_authorized_to_update_old_experts():
    for category in ('conflicting','semantic','unrelated','unsupported_plan'):
        assert GUARD_TEST[category][0]=='PENDING'
    for category in ('negation_join','negation_reverse','negation_shift'):
        assert GUARD_TEST[category][0] in PLANS


@pytest.mark.parametrize('seed', [20261113, 20261114])
def test_reproduces_reports_without_moving_immutable_weights(seed):
    report=run(seed)
    assert report['training_action_labels_supplied'] is True
    assert report['experts_unchanged'] is True
    assert report['expert_heldout']=={'JOIN':1.0,'REVERSE':1.0,'SHIFT_FIRST':1.0}
    assert report['supported_unseen_prompts_and_pairs']['cases']==720
    assert report['unanswerable_case_count']==600
    assert set(report['heldout_probe_families'])==set(GUARD_TEST)
    for k,data in report['heldout_probe_families'].items():
        assert data['expected']==GUARD_TEST[k][0]
        assert data['baseline']['cases']==150
        assert data['trained_guard']['cases']==150
        for model in ('baseline','trained_guard'):
            assert 0<=data[model]['accuracy']<=1
    # No outcome threshold silently changed to obtain a good research score.
    assert report['false_execution_rate_on_unanswerable']>=0
