"""Focused, local E131 integrity and scientific negative controls."""
import copy, json
from dataclasses import replace
import numpy as np
import pytest
import torch
import e131_retention as E

@pytest.fixture(scope='module')
def results():
    return json.loads((E.HERE/'results'/'RESULTS.json').read_text())

def test_inherited_581_file_archive_verification():
    assert E.B.verify_archive()==581

@pytest.mark.parametrize('seed',E.SEEDS)
def test_original_frozen_models_and_saved_children(seed,results):
    parent,ck,old,h=E.B.load_parent(seed)
    rec=next(s for s in results['seeds'] if s['seed']==seed)
    assert rec['parent_sha256']==h['e129_sha']
    child=torch.load(E.HERE/'results'/f'seed_{seed}_arms.pt',weights_only=True)
    assert child['parent_e129_sha256']==h['e129_sha']
    assert child['parent_e128_sha256']==h['e128_sha']
    assert child['original_fingerprint']==E.B.E129.fingerprint(parent)
    for name in ('full','replay','fisher','selective'):
        m=E.B.clone_neural(parent);m.load_state_dict(child['models'][name]);m.eval()
        assert E.B.E129.fingerprint(m)==child['child_fingerprints'][name]
        assert E.B.E129.fingerprint(m)!=E.B.E129.fingerprint(parent)
    before=parent.state_dict();a=child['models']['selective']
    assert all(torch.equal(before[k],a[k]) for k in before if not k.startswith('net.4.'))
    assert any(not torch.equal(before[k],a[k]) for k in before if k.startswith('net.4.'))

def test_oracle_hidden_relationship_cannot_enter_input_features():
    _,_,old,_=E.B.load_parent(1301)
    world=E.B.CHALLENGE.challenge(np.random.default_rng(13173),'mixed_lags')
    _,x,n,p,_=E.B.E129.extract(world,old)
    altered=replace(world,parents=np.full_like(world.parents,-1),lags=np.full_like(world.lags,-1),leaks=np.zeros_like(world.leaks))
    _,x2,n2,p2,_=E.B.E129.extract(altered,old)
    assert np.array_equal(x,x2) and np.array_equal(n,n2) and np.array_equal(p,p2)

def test_disjoint_train_dev_test_and_old_memory_splits():
    _,_,old,_=E.B.load_parent(1301)
    tr=E.stack(E.cases(1301,old,'train'));dv=E.stack(E.cases(1301,old,'dev'));te=E.stack(E.cases(1301,old,'test'))
    mem=E.stack(E.old_cases(1301,old,'memory'));ret=E.stack(E.old_cases(1301,old,'retention'))
    assert (tr['n_net'],dv['n_net'],te['n_net'],mem['n_net'],ret['n_net'])==(168,84,168,112,192)
    assert not np.array_equal(tr['X'][:20],dv['X'][:20])
    assert not np.array_equal(dv['X'][:20],te['X'][:20])
    assert not np.array_equal(mem['X'][:20],ret['X'][:20])

def test_replay_budget_and_update_count(results):
    for s in results['seeds']:
        a=s['audits']
        assert a['train_networks']==168 and a['updates_per_arm']>=160
        assert a['same_audits_for_all'] is True
        assert a['actual_current_labels']['full']==a['audited_current_pairs']
        assert a['actual_current_labels']['replay']+a['replay_old_labels']==a['audited_current_pairs']
        assert a['trainable_params']['full']==1793 and a['trainable_params']['selective']==17
        assert a['audited_positive_pairs']>0 and a['replay_old_labels']>0

def test_dev_selected_thresholds_are_in_scope(results):
    for row in results['seeds']:
        assert all(0 <= t <= 1.000001 for t in row['thresholds'].values())
        # Inspect protocol and source to establish dev-only selection; tests cannot prove absence of leakage in unaudited future code.
    assert results['config']['fisher_lambda']==20
    assert results['config']['replay_ratio']==.2

def test_counts_utilities_and_failure_flags(results):
    sh=results['aggregate']['shifted'];ret=results['aggregate']['retention']
    assert (sh['networks'],sh['pairs'])==(504,10080)
    assert (ret['networks'],ret['pairs'])==(576,11520)
    assert all(not gate['passed'] for gate in results['acceptance_gates'].values())
    for split in (sh,ret):
        for name, m in split['methods'].items():
            assert m['tp']+m['fp']+m['abstained']==split['pairs']
            assert m['fn']+m['tp']==split['positive_links']
            assert m['utility']==round((m['tp']-3*m['fp']+.1*m['abstained'])/split['pairs'],7)
    assert ret['methods']['replay']['fp']>ret['methods']['static']['fp']

def test_statistical_uncertainty_reports_conditional_seeds(results):
    out=results['aggregate']['shifted']['bootstrap_vs_static']
    assert len(out)==5
    assert all(len(v['ci95_conditional'])==2 for v in out.values())