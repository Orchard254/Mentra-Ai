"""E130 focused offline regression checks for the authentic E129 archive lineage."""
from __future__ import annotations
import copy, json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch
import e130_authentic as X

@pytest.fixture(scope='module')
def evidence():
    return json.loads((X.HERE/'results'/'RESULTS.json').read_text())


def test_full_inherited_archive_sha256():
    assert X.verify_archive()==581


@pytest.mark.parametrize('seed',X.SEEDS)
def test_saved_parent_and_e128_unchanged(seed,evidence):
    original,ck,old,h=X.load_parent(seed)
    rec=next(x for x in evidence['seeds'] if x['seed']==seed)
    assert h==rec['old_checkpoint_hashes']
    assert X.E129.fingerprint(original)==ck['fingerprint']
    assert X.E129.fingerprint(old)==ck['old_e128_fingerprint']
    child=torch.load(X.HERE/'results'/f'seed_{seed}_feedback.pt',weights_only=True,map_location='cpu')
    assert child['parent_checkpoint_sha256']==h['e129_sha']
    assert child['parent_fingerprint']==ck['fingerprint']
    assert child['old_e128_sha256']==h['e128_sha']
    assert child['model_fingerprints']['neural']!=ck['fingerprint']
    assert child['audit']['parent_fingerprint_unchanged'] is True
    net=X.E129.EvidenceGate();net.load_state_dict(child['models']['neural'])
    assert X.E129.fingerprint(net)==child['model_fingerprints']['neural']


def test_hidden_copy_graph_not_in_inference_features():
    _,_,old,_=X.load_parent(1301)
    rng=np.random.default_rng(130000)
    c=X.CHALLENGE.challenge(rng,'mixed_lags')
    pairs,x,n,p,_=X.E129.extract(c,old)
    alt=replace(c,parents=np.full_like(c.parents,-1),lags=np.full_like(c.lags,-1),leaks=np.zeros_like(c.leaks))
    pairs2,x2,n2,p2,_=X.E129.extract(alt,old)
    assert pairs==pairs2
    assert np.array_equal(x,x2)
    assert np.array_equal(n,n2)
    assert np.array_equal(p,p2)
    assert not np.array_equal(np.array([c.parents[b]==a for a,b in pairs]),np.zeros(20,bool))


def test_rng_streams_and_partition_counts():
    _,_,old,_=X.load_parent(1301)
    tr=X.make_dataset(1301,old,'train')
    de=X.make_dataset(1301,old,'dev')
    te=X.make_dataset(1301,old,'test')
    assert (tr['n_net'],de['n_net'],te['n_net'])==(210,140,210)
    assert len(te['y'])==210*20
    assert not np.array_equal(tr['X'][:20],de['X'][:20])
    assert not np.array_equal(de['X'][:20],te['X'][:20])


def test_feedback_models_update_only_children(evidence):
    for seed in X.SEEDS:
        ck=torch.load(X.HERE/'results'/f'seed_{seed}_feedback.pt',weights_only=True)
        assert ck['audit']['positive_feedback']>0
        assert ck['audit']['negative_feedback']>0
        assert ck['audit']['updates_per_model']>=200
        assert ck['model_fingerprints']['neural']!=ck['parent_fingerprint']
        assert ck['model_fingerprints']['shuffled']!=ck['parent_fingerprint']


def test_development_null_gate_and_no_test_selection(evidence):
    for row in evidence['seeds']:
        dev=row['results']['dev']
        for model in ['static_e129','feedback_neural','shuffled_feedback','original_logistic','feedback_logistic']:
            assert dev['by_mode']['no_copy'][model]['fp']==0
            assert dev['by_mode']['broadcast_contamination'][model]['fp']==0
        assert 'heldout_challenge' in row['results']
        assert 'retention_e129_family' in row['results']


def test_report_metrics_and_uncertainty(evidence):
    held=evidence['aggregate']['heldout_challenge']
    assert held['n_networks']==630 and held['n_pairs']==12600
    assert held['methods']['static_e129']['true_links']==held['methods']['feedback_neural']['true_links']
    assert held['paired_bootstrap_neural_vs_static']['network_bootstrap_95pct'][0] < 0 < held['paired_bootstrap_neural_vs_static']['network_bootstrap_95pct'][1]
    assert evidence['aggregate']['retention_e129_family']['n_networks']==480
    assert held['methods']['shuffled_feedback']['tp'] < held['methods']['feedback_neural']['tp']


def test_utility_definition_and_all_abstain_control():
    y=np.array([1,0,1,0],bool)
    assert X.metric(y,np.array([1,0,0,1],bool))['utility']==round((1-3+.2)/4,7)
    assert X.metric(y,np.zeros(4,bool))['utility']==.1
    rng=np.random.default_rng(44)
    a=rng.integers(0,2,size=20).astype(bool)
    b=np.zeros(20,bool)
    boots=X.paired_bootstrap({'y':a},{'feedback_neural':b,'static_e129':b})
    assert boots['mean_utility_difference']==0
    assert boots['network_bootstrap_95pct']==[0.0,0.0]