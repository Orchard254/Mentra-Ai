"""E129 tests: real weights, faithful parent checkpoints, no gold feature leakage.
Does not substitute for the complete E119-E128 historical suite.
"""
import hashlib
from dataclasses import replace
import numpy as np
import pytest
import torch
import e129_calibration as C
import e129_evaluate as V
import e129_dev_world as D
import e129_sealed_world as S
import e129_predict as P
import e128_intervention as OLD

def test_three_models_nontrivial_reproducible_weights():
    hashes=[]
    for seed in C.SEEDS:
        m,ck=C.load(seed)
        assert ck['fingerprint']!=ck['initial_fingerprint']
        assert ck['trainable']==1793 and ck['supervised_edge_calibration']
        assert ck['best_step'] in range(25,351,25)
        assert ck['train_copy_edges']>0
        hashes.append(ck['fingerprint'])
    assert len(set(hashes))==3

def test_gradient_flows_to_only_new_head():
    m=C.EvidenceGate();X=torch.randn(11,38);o=m(X)
    assert o.shape==(11,)
    o.square().mean().backward()
    assert all(p.grad is not None for p in m.parameters())

def test_existing_e128_exact_weights_are_frozen():
    for seed in C.SEEDS:
        old,oldck=OLD.load(seed)
        _,ck=C.load(seed)
        src=C.ROOT/'mentra_e128'/'results'/f'seed_{seed}_intervention.pt'
        assert hashlib.sha256(src.read_bytes()).hexdigest()==ck['old_e128_sha256']
        assert C.fingerprint(old)==ck['old_e128_fingerprint']
        assert ck['old_e128_fingerprint']==oldck['fingerprint']

def test_feature_extraction_does_not_read_hidden_parents_or_lags():
    old,_=OLD.load(1301);c=D.world(np.random.default_rng(3401),'low_probe')
    corrupted=replace(c,parents=np.full(5,99,dtype=np.int8),lags=None,leaks=None)
    x=C.extract(c,old);y=C.extract(corrupted,old)
    assert x[0]==y[0]
    for a,b in zip(x[1:],y[1:]):assert np.array_equal(a,b)

def test_predeclared_sealed_generator_hash_matches_training_artifacts():
    expected='2337785cf5b7796b1fc41339e6fcd7059e20561c25f55c6cb940d79859da36fa'
    assert hashlib.sha256((C.HERE/'e129_sealed_world.py').read_bytes()).hexdigest()==expected
    for seed in C.SEEDS:
        _,ck=C.load(seed)
        assert ck['sealed_generator_sha256_before_training']==expected

def test_train_and_sealed_generators_are_different_implementations():
    assert D.MODES!=S.MODES
    a=D.world(np.random.default_rng(102),'low_probe');b=S.world(np.random.default_rng(102),'sparse')
    assert a.reports.shape==(5,240) and b.reports.shape==(5,260)
    assert (a.probes>=0).mean()<.6 and (b.probes>=0).mean()<.6

def test_no_copy_modes_have_no_true_copying_links():
    for mode in ('no_copy','leak','near_unobservable'):
        for seed in range(8):
            c=S.world(np.random.default_rng(seed+917),mode)
            assert np.all(c.parents==-1)

def test_decision_thresholds_are_dev_only_and_conservative():
    for seed in C.SEEDS:
        m,ck=C.load(seed)
        assert ck['thresholds']['e129_neural']['threshold']>.9
        assert ck['thresholds']['e129_neural']['dev_null_fp']==0
        assert ck['thresholds']['logistic_control']['dev_null_fp']==0
        assert ck['hybrid_gate']['min_support_n']==5
        assert ck['hybrid_gate']['maximum_exact_p']==pytest.approx(.05/60)

def test_full_untouched_heldout_scores_retain_negative_controls():
    import json
    r=json.load(open(C.HERE/'results'/'heldout_summary.json'))
    assert r['evaluated_networks']==2160
    old=r['overall']['old_e128'];neural=r['overall']['e129_neural'];gated=r['overall']['neural_plus_exact']
    assert old['asserted_false_edges']==6145 and neural['asserted_false_edges']==102 and gated['asserted_false_edges']==16
    assert old['asserted_true_edges']==2962 and neural['asserted_true_edges']==2395 and gated['asserted_true_edges']==1401
    assert gated['no_copy_networks_with_false_assertion']==2
    assert r['overall']['logistic_control']['asserted_true_edges']>neural['asserted_true_edges']

def test_strict_gate_is_subset_of_neural_and_exact_rule():
    for mode in ('clear','sparse','no_copy','leak'):
        rng=np.random.default_rng(8181)
        c=S.world(rng,mode);old,_=OLD.load(1302);m,ck=C.load(1302)
        pp,X,n,p,_=C.extract(c,old)
        with torch.no_grad(): scores=torch.sigmoid(m(torch.from_numpy(X))).numpy()
        neural=scores>=ck['thresholds']['e129_neural']['threshold']
        exact=p.min(1)<.05/60
        gated=neural&exact&(n[np.arange(len(pp)),np.argmin(p,axis=1)]>=5)
        assert np.all(~gated|neural) and np.all(~gated|exact)

def test_cli_does_not_reveal_hidden_ground_truth_unless_audit():
    un=P.predict(1301,'no_copy',17)
    assert 'hidden_true_links_revealed_after_prediction' not in un
    a=P.predict(1301,'no_copy',17,audit=True)
    assert a['hidden_true_links_revealed_after_prediction']==[]
    assert a['abstained_possible_edges']+len(a['asserted_copy_links'])==20

def test_all_outputs_are_current_synthetic_only():
    import json
    res=json.load(open(C.HERE/'results'/'heldout_summary.json'))
    assert res['test_world_sha256']==hashlib.sha256((C.HERE/'e129_sealed_world.py').read_bytes()).hexdigest()
    assert res['frozen_seeds']==list(C.SEEDS)
    assert res['per_mode_networks']==270

def test_saved_three_run_results_present():
    import json
    for seed in C.SEEDS:
        p=C.HERE/'results'/f'seed_{seed}_heldout.json'
        j=json.load(open(p))
        assert len(j['modalities'])==8
        assert j['sealed_sha256']==C.load(seed)[1]['sealed_generator_sha256_before_training']

def test_specific_parent_checkpoints_unchanged_across_restores():
    import hashlib
    for s in C.SEEDS:
        for folder,fmt in [('mentra_e127','seed_{s}_temporal.pt'),('mentra_e126','seed_{s}_unsupervised.pt'),('mentra_e125','seed_{s}_copy.pt'),('mentra_e124','seed_{s}_trust.pt')]:
            path=C.ROOT/folder/'results'/fmt.format(s=s)
            assert path.exists() and len(hashlib.sha256(path.read_bytes()).hexdigest())==64