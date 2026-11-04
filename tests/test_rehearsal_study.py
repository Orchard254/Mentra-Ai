"""Tests for preregistered, no-final-test rehearsal calibration."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mentra.rehearsal_study import protocol, verify_protocol, summarize_arm


def test_protocol_is_deterministic_and_verifies_external_sources():
    p=protocol()
    assert p==protocol()
    verify_protocol(json.loads(json.dumps(p)))
    assert p['diagnostic_only'] is True
    assert 'final' in p['exposed_data']
    assert p['steps_per_policy_per_seed']==160


def test_protocol_cannot_be_tampered_or_overbudget():
    p=protocol()
    p['lr']=0.005
    with pytest.raises(ValueError): verify_protocol(p)
    with pytest.raises(ValueError):protocol(steps=999)


def test_summary_uses_raw_last_step_not_selected_value():
    def ret(v):
        return {'old_qa':{'who':v,'action':1},'grammar':{'who':{'accuracy':v},'action':{'accuracy':1}},
                'old_order':{s:{'accuracy':v} for s in ('first_who','last_who','first_action','last_action')},
                'copy':1,'language_loss':0.5}
    arm={'history':[{'retention':ret(0.4),'retention_pass':False,
                     'new_validation':{'complete_sentences':{'correct':7}}}],
         'starting_retention':ret(1.0),'best_step':0,
         'selected_validation':{'aggregate':{'complete_sentences':{'correct':0}}},
         'training_seconds':2.0}
    result=summarize_arm(arm)
    assert result['last_step_retention']['qa_who']==0.4
    assert result['selected_step_from_exposed_validation']==0
    assert result['raw_complete_validation']==7
    assert result['selected_complete_validation']==0
