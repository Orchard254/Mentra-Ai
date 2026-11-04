"""V0.14 preregistered fresh formats and strict per-role rehearsal integrity."""
import json
from random import Random

import pytest

from mentra.order_curriculum import NEW_SKILLS
from mentra.rehearsal_policy import rehearsal_coverage, role_regression_failures
from mentra.retention_transfer_v014 import (
    PILOT_SEED, SEEDS, TRAIN, VALIDATION, FINAL, POLICIES,
    check_formats, examples_for_step, family_cases, lexicons, protocol,
    verify_protocol,
)
from mentra.transfer_curriculum import available_lexicons, make_pairs, qa_samples, normalized_role_scores


def test_v014_form_splits_exclude_prior_structures_and_fit_context():
    check_formats()
    assert len(TRAIN)==6 and len(VALIDATION)==len(FINAL)==3
    assert not (set(TRAIN) & (set(VALIDATION.values()) | set(FINAL.values())))
    assert set(VALIDATION.values()).isdisjoint(FINAL.values())


def test_v014_global_new_words_disjoint_from_all_v012():
    vocab=lexicons(); prior=available_lexicons((1210,1212,1213))
    present=[]
    old={w for parts in prior.values() for stage in parts.values() for words in stage.values() for w in words}
    for parts in vocab.values():
        for stage in parts.values():
            for words in stage.values():
                present.extend(words)
    assert len(present)==len(set(present))
    assert set(present).isdisjoint(old)
    assert all(len(w)==5 for w in present)


def test_counterfactual_reversal_all_four_roles_and_each_family():
    seed=SEEDS[0]
    data=family_cases(lexicons()[seed],seed,'val')
    assert set(data)==set(VALIDATION)
    for family,cases in data.items():
        assert {len(cases[s]) for s in NEW_SKILLS}=={24}
        for i in range(0,24,2):
            assert cases['first_who'][i].answer==cases['last_who'][i+1].answer
            assert cases['first_action'][i].answer==cases['last_action'][i+1].answer
        assert len({r.sentence for r in cases['first_who']})==24
    with pytest.raises(ValueError):family_cases(lexicons()[seed],seed,'train')


def test_equal_new_task_batches_for_paired_policy_runs():
    data=lexicons()[SEEDS[0]]['train']
    pairs=make_pairs(data,seed=SEEDS[0],stage='train',train_pairs=15)
    x=examples_for_step(Random(1412+83),data,pairs,9,'diverse')
    y=examples_for_step(Random(1412+83),data,pairs,9,'diverse')
    assert [(i.prompt,i.answer) for i in x]==[(i.prompt,i.answer) for i in y]
    assert len(x)==16 and len(set(i.sentence for i in x))>2
    with pytest.raises(ValueError):examples_for_step(Random(1),data,pairs,3,'restricted')


def test_balanced_vs_tilt_all_roles_seen_equal_replay_budget():
    a=rehearsal_coverage('v0.12',240,'balanced')
    b=rehearsal_coverage('v0.12',240,'first_actor_tilt')
    assert sum(a['prior_order'].values())==sum(b['prior_order'].values())==24
    assert b['prior_order']['first_who']>a['prior_order']['first_who']
    assert all(b['prior_order'][k]>0 for k in NEW_SKILLS)
    assert a['old_qa']==b['old_qa'] and a['grammar']==b['grammar']
    assert POLICIES==('balanced','first_actor_tilt')


def test_role_guard_catches_first_actor_regression_without_overreacting_to_mean():
    initial={k:1. for k in ('qa_who','qa_action','grammar_who','grammar_action',
       'order_first_who','order_last_who','order_first_action','order_last_action')}
    newer={**initial,'order_first_who':0.8}
    assert 'order_first_who' in role_regression_failures(initial,newer)
    newer['order_first_who']=0.9
    assert role_regression_failures(initial,newer)=={}


def test_frozen_protocol_must_match_inputs_and_source_hash():
    p=protocol()
    verify_protocol(json.loads(json.dumps(p)))
    assert set(p['split_sha256'])=={'1410','1412','1413'}
    p['rehearsal_policies']=['balanced','legacy']
    with pytest.raises(ValueError):verify_protocol(p)


def test_normalized_retention_includes_all_old_roles():
    metric={'old_qa':{'who':1.0,'action':1.0},
        'grammar':{s:{'accuracy':.9} for s in ('who','action')},
        'old_order':{s:{'accuracy':.8} for s in NEW_SKILLS}}
    normalized=normalized_role_scores(metric)
    assert len(normalized)==8
    assert normalized['order_first_who']==.8
