"""Focused E127 tests; run all inherited E119–E126 regressions separately."""
import sys,hashlib,copy
from pathlib import Path
import numpy as np,torch,pytest
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'mentra_e126'),str(ROOT/'mentra_e125'),str(ROOT/'mentra_e124'),str(ROOT/'mentra_e119')]
import e127_world as W
import e127_temporal as M
import e127_controls as C
import e127_predict as Q
import e126_unsupervised as E
import e125_hidden_copies as P
import e124_trust as T
from e119_relational_transfer import fingerprint

def test_generator_all_modes_novelist():
    for kind in W.SCENARIOS:
        c=W.networks(53,3,kind,H=80)
        assert len(c)==3
        assert all(v.historical.shape==(5,80) and v.verified.shape==(80,) for v in c)

def test_independent_no_copy():
    cases=W.networks(75,70,'counterfactual_no_copy')
    assert all(list(x.roots)==list(range(5)) and not (x.parents>=0).any() for x in cases)

def test_delays_generated_are_genuine():
    rng=np.random.default_rng(881);delays=[]
    for _ in range(45):
        c,h=W.generate(rng,'delayed');delays.extend([lag for idx,lag in enumerate(h['delays']) if c.parents[idx]>=0])
    assert 1 in delays and 2 in delays and 0 not in delays

def test_feature_no_current_gold_or_origins():
    c=W.networks(15,1,'combined')[0];a=M.observed_features(c.historical,c.verified,0,1)
    assert len(a)==M.FDIM and np.isfinite(a).all()
    poisoned=copy.deepcopy(c);poisoned.gold=-999;poisoned.roots=None
    poisoned.parents=None;poisoned.source_p=None;poisoned.current[:]=9
    b=M.observed_features(poisoned.historical,poisoned.verified,0,1)
    np.testing.assert_array_equal(a,b)

def test_new_model_has_true_gradient():
    torch.set_num_threads(1);m=M.TemporalDependence();batch=M.training_data(817,n=8)
    before=[x.detach().clone() for x in m.parameters()]
    opt=torch.optim.Adam(m.parameters(),lr=.01)
    loss=torch.nn.functional.binary_cross_entropy(M.mixture_prob(m(batch[0]),batch[1],batch[2]),batch[3])
    opt.zero_grad();loss.backward();opt.step()
    assert any(not torch.equal(p,b) for p,b in zip(m.parameters(),before))

def test_new_model_weights_and_normalization():
    for seed in M.SEEDS:
        m,ck=M.load(seed)
        assert ck['new_params']==1756
        assert fingerprint(m)==ck['fingerprint']
        q=m(torch.zeros(4,M.FDIM))
        assert q.shape==(4,4)
        assert torch.allclose(q.sum(1),torch.ones(4),atol=1e-5)

def test_old_model_frozen_and_unchanged():
    for seed in M.SEEDS:
        old,oldck=E.load(seed);copy_net,copyck=P.load(seed);trust,trustck=T.load(seed)
        fingerprints=[fingerprint(x) for x in (old,copy_net,trust)]
        cases=W.networks(seed*23,2,'combined')
        new,ck=M.load(seed)
        for c in cases:M.temporal_group(c,new)
        assert fingerprints==[fingerprint(x) for x in (old,copy_net,trust)]

def test_new_vs_old_observed_results():
    import json
    j=json.loads((HERE/'results'/'summary.json').read_text())
    assert sum(z['tests']['delayed']['E127_new']['exact_groups'] for z in j['runs'])==352
    assert sum(z['tests']['delayed']['E126_frozen']['exact_groups'] for z in j['runs'])==49
    assert sum(z['tests']['counterfactual_no_copy']['E127_new']['exact_groups'] for z in j['runs'])==274

def test_statistical_baseline_can_beat_neural():
    import json
    c=json.loads((HERE/'results'/'controls.json').read_text())
    assert sum(z['tests']['delayed']['lag_bayes']['correct'] for z in c['runs'])==484
    assert sum(z['tests']['delayed']['E127_q50']['correct'] for z in c['runs'])==352

def test_fresh_confirmation_separate_seed():
    import json
    c=json.loads((HERE/'results'/'confirmation.json').read_text())
    assert sum(z['tests']['common_shock']['new_E127']['correct'] for z in c['runs'])==81
    assert sum(z['tests']['common_shock']['fixed_lag_likelihood']['correct'] for z in c['runs'])==188

def test_cli_audit_hides_truth_by_default():
    a=Q.inspect(1301,'delayed',17,audit=False)
    assert 'EVALUATION_ONLY_NOT_USED_FOR_INFERENCE' not in a
    b=Q.inspect(1301,'delayed',17,audit=True)
    assert b['E127_groups']==a['E127_groups']
    assert b['EVALUATION_ONLY_NOT_USED_FOR_INFERENCE']['true_current_answer'] in (0,1)

def test_threshold_controls_posthoc_not_selection():
    import json
    c=json.loads((HERE/'results'/'confirmation.json').read_text())
    assert 'E127_conservative_posthoc_q70' in c['runs'][0]['tests']['delayed']
    assert M.load(1301)[1]['group_threshold']==.5

if __name__=='__main__':pytest.main(['-q',__file__])