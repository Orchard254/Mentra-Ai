"""Focused E126 regression tests. Test origins used only as EVAL ground truth."""
from __future__ import annotations
import inspect, ast, copy, json, hashlib, sys
from pathlib import Path
import numpy as np
import pytest
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import e126_unsupervised as E
import E126_CONTROLS as C
import e125_hidden_copies as P
import e124_trust as T
from e119_relational_transfer import fingerprint

def test_e126_params_are_new_and_saved():
    assert sum(p.numel() for p in E.DependenceNet().parameters())==625
    for seed in E.SEEDS:
        m,ck=E.load(seed)
        assert ck['training_supervision'].startswith('holdout observed report')
        assert all(not p.requires_grad for p in m.parameters())
        assert ck['best_step'] in range(25,451,25)
        assert fingerprint(m)==ck['fingerprint']

def test_training_uses_only_historic_observations(monkeypatch):
    original=P.generate
    class NoLabels:
        def __init__(self,net):self.historical=net.historical;self.verified=net.verified
        @property
        def roots(self):raise AssertionError('Training illegally read true provenance')
        @property
        def parents(self):raise AssertionError('Training illegally read copying parents')
        @property
        def gold(self):raise AssertionError('Training illegally read current answer')
        @property
        def source_p(self):raise AssertionError('Training illegally read latent source reliability')
    monkeypatch.setattr(P,'generate',lambda *a,**kw:NoLabels(original(*a,**kw)))
    data=E.observable_training_views(839,3,views=1)
    assert data[0].shape==(60,12)
    assert data[2].shape==data[3].shape==(60,16)
    assert np.all((data[3]>=0)&(data[3]<=1))

def test_same_observation_batch_is_reproducible():
    a=E.observable_training_views(201,3,views=1)
    b=E.observable_training_views(201,3,views=1)
    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)

def test_training_is_real_gradient_on_report_prediction():
    data=tuple(torch.from_numpy(x) for x in E.observable_training_views(335,6,views=1))
    net=E.DependenceNet(); opt=torch.optim.AdamW(net.parameters(),lr=.02)
    before=fingerprint(net)
    loss=E.predictive_loss(net,data)
    loss.backward()
    assert sum(float(p.grad.abs().sum()) for p in net.parameters())>0
    opt.step()
    assert fingerprint(net)!=before
    assert torch.isfinite(E.predictive_loss(net,data))

def test_model_has_lower_predictive_dev_loss_than_random_initialization():
    for seed in E.SEEDS:
        m,ck=E.load(seed)
        d=E.observable_training_views(seed*461+19,250,confs=(.02,.06,.12,.22),views=1)
        d=tuple(torch.from_numpy(x) for x in d)
        torch.manual_seed(seed+126000)
        untrained=E.DependenceNet()
        with torch.no_grad():
            learned=float(E.predictive_loss(m,d));random=float(E.predictive_loss(untrained,d))
        assert learned<random-.001,(seed,learned,random)
        assert abs(learned-ck['dev_prediction_nll'])<1e-6

def test_parent_weights_are_unchanged_during_new_inference():
    m,_=E.load(1301);sup,_=P.load(1301);trust,_=T.load(1301)
    old=(fingerprint(sup),fingerprint(trust))
    net=P.networks(323,4)
    E.grouping(net,m,sup,P.load(1301)[1])
    assert (fingerprint(sup),fingerprint(trust))==old

def test_no_origin_provenance_used_by_new_predictor():
    m,_=E.load(1302);net=P.networks(883,5)
    original=E.grouping(net,m)[0]['unsupervised']
    for q in net:
        q.roots=np.arange(len(q.roots))
        q.parents[:]=-1
        q.gold=1-q.gold
        q.source_p[:]=.05
    after=E.grouping(net,m)[0]['unsupervised']
    assert after==original

def test_grouping_changes_when_error_history_changes():
    m,_=E.load(1301);net=P.networks(923,60)
    a=E.grouping(net,m)[0]['unsupervised']
    rng=np.random.default_rng(299)
    altered=copy.deepcopy(net)
    for q in altered:
        for j in range(len(q.historical)):
            rng.shuffle(q.historical[j])
    b=E.grouping(altered,m)[0]['unsupervised']
    assert any(x!=y for x,y in zip(a,b))

def test_exact_group_scoring_is_evaluation_only():
    cases=P.networks(3305,40)
    m,_=E.load(1303)
    groups=E.grouping(cases,m)[0]['unsupervised']
    assert 0<E.exact_groups(cases,groups)<40
    assert 0<=E.pair_f1(cases,groups)['f1']<=1

def test_em_statistical_control_has_no_group_labels():
    cases=P.networks(3319,30)
    fake=copy.deepcopy(cases)
    for c in fake:c.roots[:]=-999;c.parents[:]=-999;c.gold=-1
    a=C.unsupervised_likelihood_clusters(cases)
    b=C.unsupervised_likelihood_clusters(fake)
    assert a==b

def test_report_measured_numbers():
    obj=json.loads((HERE/'results'/'summary.json').read_text())
    got=sum(row['tests']['main']['unsupervised']['complete_groups'] for row in obj['seeds'])
    supervised=sum(row['tests']['main']['e125_supervised']['complete_groups'] for row in obj['seeds'])
    assert got==1269 and supervised==1285
    assert len(obj['seeds'])==3

def test_short_history_and_confounds_are_failure_cases():
    obj=json.loads((HERE/'results'/'summary.json').read_text())
    assert sum(x['tests']['confounded']['unsupervised']['complete_groups'] for x in obj['seeds'])==722
    assert sum(x['tests']['weak']['unsupervised']['complete_groups'] for x in obj['seeds'])==804

def test_paired_stats_are_reproducible():
    s=json.loads((HERE/'results'/'paired.json').read_text())
    assert s['tests']['main']['n']==1050
    a=s['tests']['main']['contrasts']['e126_minus_e125_supervised']['exact']
    assert a['mean']<0 and a['lower95']<0

def test_e125_neural_supervision_not_reused_for_train():
    source=inspect.getsource(E.observable_training_views)+inspect.getsource(E.train_one)
    tree=ast.parse(source)
    forbidden={"roots","parents","source_p","gold"}
    assert not [n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute) and n.attr in forbidden]
    assert not [n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and n.id in {"as_examples","pair_actual"}]
