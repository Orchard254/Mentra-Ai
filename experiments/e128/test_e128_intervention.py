"""Focused E128 regression: preserve positive evidence AND falsifying failures."""
import hashlib
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
import pytest
import e128_intervention as E
import e128_controls as C
import e128_challenge_world as W


def test_seeded_world_is_deterministic():
    a=E.world(np.random.default_rng(107),'delayed')
    b=E.world(np.random.default_rng(107),'delayed')
    for col in ('reports','verified','probes','canaries','parents','lags','leaks'):
        assert np.array_equal(getattr(a,col),getattr(b,col))


def test_hidden_relationship_labels_never_used_in_train_features():
    a=E.world(np.random.default_rng(408),'combined')
    fake=replace(a,parents=np.full(5,88,dtype=np.int8),lags=np.full(5,99,dtype=np.int8),leaks=np.full(240,79,dtype=np.int8))
    for x,y in zip(E.pair_training_case(a),E.pair_training_case(fake)):
        assert np.array_equal(x,y)
    for src,dst in E.ordered_pairs():
        assert np.array_equal(E.feature(a,src,dst),E.feature(fake,src,dst))


def test_training_features_have_no_current_gold():
    a=E.world(np.random.default_rng(190),'drift')
    other=replace(a,parents=None,lags=None,leaks=None)
    assert all(np.array_equal(x,y) for x,y in zip(E.pair_training_case(a),E.pair_training_case(other)))


def test_parameter_count_and_gradient():
    m=E.InterventionNet()
    assert sum(p.numel() for p in m.parameters())==1844
    x=torch.rand(6,E.FEAT);q=m(x)
    assert q.shape==(6,4)
    assert torch.allclose(q.sum(1),torch.ones(6))
    loss=q[:,1].square().mean();loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.parameters())


def test_saved_checkpoints_reload_exact():
    for seed in E.SEEDS:
        m,ck=E.load(seed)
        assert E.fingerprint(m)==ck['fingerprint']
        assert ck['trainable']==1844 and ck['fingerprint']!=ck['initial_fingerprint']
        assert ck['best_step']>=25


def test_parent_models_remain_frozen_and_distinct():
    checks=[]
    for seed in E.SEEDS:
        models=[E.E127.load(seed)[0],E.E126.load(seed)[0],E.E125.load(seed)[0],E.E124.load(seed)[0]]
        digests=[E.fingerprint(v) for v in models]
        m,_=E.load(seed)
        _=E.predicted(m,E.world(np.random.default_rng(seed),'delayed'))
        assert digests==[E.fingerprint(v) for v in models]
        checks.append(digests)
    assert len({x[0] for x in checks})==3


def test_queries_are_directed_and_no_self_edges():
    pairs=E.ordered_pairs(5)
    assert len(pairs)==20 and len(set(pairs))==20
    assert all(a!=b for a,b in pairs)
    assert (0,1) in pairs and (1,0) in pairs


def test_no_copy_truth_has_zero_direct_edges():
    for mode in ['no_copy','leak']:
        for seed in range(10):
            c=E.world(np.random.default_rng(seed+100),mode)
            assert np.all(c.parents<0)


def test_fixed_statistical_rule_is_not_tuned_on_gold():
    c=E.world(np.random.default_rng(701),'no_copy')
    a=C.bayes_direction(c);b=E.classical_randomization(c)
    assert len(a[1])==20 and len(b[1])==20
    c2=replace(c,parents=np.array([99]*5),lags=np.array([99]*5))
    assert np.array_equal(C.bayes_direction(c2)[1],a[1])
    assert np.array_equal(E.classical_randomization(c2)[1],b[1])


def test_intervention_label_scrambling_destroys_copying_evidence():
    m,_=E.load(1301)
    observations=[E.world(np.random.default_rng(1300+i),'delayed') for i in range(25)]
    earlier=after=0
    for k,c in enumerate(observations):
        x=C.permutation_control(m,c,2500+k)
        earlier+=x['correct_true_edges_before']
        after+=x['correct_true_edges_after_canary_shuffle']
    assert earlier>after+20


def test_distinct_generator_is_actually_different():
    r=np.random.default_rng(61)
    a=W.challenge(r,'sparse_probes')
    assert len(a.reports)==5
    assert (a.probes>=0).mean()<.65  # 45% schedule vs 90% in primary world
    q=W.challenge(np.random.default_rng(62),'two_hop')
    assert q.reports.shape==(5,240)


def test_failure_on_sparse_no_copy_remains_visible():
    m,_=E.load(1301)
    rng=np.random.default_rng(1301*951+267001+5*211)
    learned=binomial=0
    for _ in range(16):
        c=W.challenge(rng,'no_copy')
        pp,_,pred,_=E.predicted(m,c)
        _,stat,_,_=E.classical_randomization(c)
        learned+=int(E.direction_metric(c,pp,pred)['exact_directed_network'])
        binomial+=int(E.direction_metric(c,pp,stat)['exact_directed_network'])
    assert learned<binomial and binomial==16


def test_shared_broadcast_is_not_an_actual_copying_edge():
    r=np.random.default_rng(211)
    episodes=[W.challenge(r,'broadcast_contamination') for _ in range(20)]
    assert all(np.all(x.parents==-1) for x in episodes)
    assert any(np.any(x.leaks!=-1) for x in episodes)


def test_prediction_never_uses_hidden_copy_graph():
    m,_=E.load(1301)
    c=E.world(np.random.default_rng(222),'delayed')
    fake=replace(c,parents=None,lags=None,leaks=None)
    a=E.predicted(m,c);b=E.predicted(m,fake)
    for i in (1,2,3):assert np.array_equal(a[i],b[i])


def test_frozen_source_checkpoints_exist():
    for seed in E.SEEDS:
        assert (E.ROOT/'mentra_e127'/'results'/f'seed_{seed}_temporal.pt').is_file()
        assert (E.ROOT/'mentra_e126'/'results'/f'seed_{seed}_unsupervised.pt').is_file()
        assert (E.ROOT/'mentra_e125'/'results'/f'seed_{seed}_copy.pt').is_file()
        assert (E.ROOT/'mentra_e124'/'results'/f'seed_{seed}_trust.pt').is_file()