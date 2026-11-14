"""E124 focused regression tests of real saved weights and negative controls."""
import sys,hashlib,copy
from pathlib import Path
import numpy as np
import pytest,torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import e124_trust as T
import E124_CONTROLS as C
import e123_evidence_stop as E
from e119_relational_transfer import fingerprint

@pytest.fixture(scope='module')
def setup():
 torch.set_num_threads(1)
 net,ck=T.load(1301)
 source,old,policy,prov,refs=C.load_parents(1301)
 return net,ck,source,old,policy,refs

def test_actual_three_saved_checkpoints():
 fps=[]
 for s in T.SEEDS:
  n,c=T.load(s);fps.append(c['fingerprint'])
  assert fingerprint(n)==c['fingerprint']
  assert all(not p.requires_grad for p in n.parameters())
 assert len(set(fps))==3

def test_trainable_capacity_and_nontrivial_training(setup):
 net,ck,*_=setup
 assert sum(x.numel() for x in net.parameters())==2425
 torch.manual_seed(1301+124000)
 assert fingerprint(net)!=fingerprint(T.TrustNet())
 assert ck['beststep']%50==0

def test_source_identifiers_not_encoded(setup):
 net,ck,*_=setup
 b=T.make_batch(192831,12)
 p=T.scores(net,b)
 # Raw provenance labels exist in generator records only, not model features.
 for ex in b.examples:
  for group in ex['origins']:group['source_id']='any-unseen-id'
 assert np.array_equal(p,T.scores(net,b))
 assert b.features.shape==(12,5,6)

def test_current_ground_truth_not_used_for_prediction(setup):
 net,ck,*_=setup
 b=T.make_batch(167130,16)
 p=T.scores(net,b)
 b.target=1-b.target
 for ex in b.examples:ex['truth']=1-ex['truth']
 assert np.array_equal(p,T.scores(net,b))

def test_report_order_within_same_provenance_group_no_effect(setup):
 net,ck,*_=setup
 b=T.make_batch(192013,16,'heavy_copy')
 p=T.scores(net,b)
 for ex in b.examples:ex['reports'].reverse()
 assert np.array_equal(p,T.scores(net,b))

def test_unseen_source_history_changes_prediction(setup):
 net,ck,*_=setup
 probe=T.history_reversal_probe(net,ck['threshold'],1301101,n=60)
 assert probe['mean_abs_change']>.10
 assert probe['changed_gt_010']>=25

def test_corrected_shared_provenance_reduces_false_confidence(setup):
 net,ck,*_=setup
 r=C.counterfactuals(net,452349,250)
 assert r['bad_source_wrong']>25
 assert r['mean_false_conf_in_wrong_copied_source_correct_metadata']<r['mean_false_conf_in_wrong_copied_source_false_independence']
 assert r['fraction_correcting_false_independence_in_expected_direction']>.80

def test_raw_copied_votes_are_not_independent(setup):
 net,ck,*_=setup
 b=T.make_batch(126987,400,'heavy_copy')
 neural=T.metrics(T.scores(net,b),b.target,ck['threshold'])
 naive=T.metrics(T.raw_vote_p(b),b.target,.975)
 assert neural['brier']<naive['brier']

def test_statistical_baseline_included(setup):
 net,ck,*_=setup
 b=T.make_batch(126987,400,'heavy_copy')
 stat=T.empirical_p(b)
 assert stat.shape==(400,)
 assert np.isfinite(stat).all()
 assert np.all((stat>=0)&(stat<=1))

def test_archived_previous_neural_components_frozen(setup):
 net,ck,source,old,policy,refs=setup
 assert fingerprint(source['memory'])==refs['memory']
 assert fingerprint(source['type'])==refs['type']
 assert fingerprint(old)==refs['e121']
 assert fingerprint(policy)==refs['e123']
 assert all(not p.requires_grad for p in old.parameters())
 assert all(not p.requires_grad for p in policy.parameters())

def test_e123_saved_policy_still_predicts(setup):
 net,ck,source,old,policy,refs=setup
 c=E.make_case(source,E.TEST_ALIASES,31131,4,24,'answer')
 v=E.predict(c,old,policy)
 assert v['status'] in (E.CONTINUE,E.ANSWER,E.INSUFFICIENT,E.CONFLICT,-1)

def test_graph_uses_real_saved_e121_and_no_gold_at_inference(setup,monkeypatch):
 net,ck,source,old,policy,refs=setup
 c=E.make_case(source,E.TEST_ALIASES,32233,5,24,'missing')
 gold=E.exact_oracle(c)
 monkeypatch.setattr(E,'exact_oracle',lambda *args,**kw: (_ for _ in ()).throw(AssertionError('oracle used in inference')))
 cur,hops,status,trace=C.route_frozen_graph(c,old)
 assert status=='endpoint' and cur==gold['node'] and hops==gold['hops']

def test_repeated_batch_reproducible(setup):
 net,ck,*_=setup
 a=T.make_batch(344243,40)
 b=T.make_batch(344243,40)
 assert np.array_equal(a.features,b.features)
 assert np.array_equal(a.target,b.target)
 assert np.array_equal(T.scores(net,a),T.scores(net,b))

def test_old_saved_checkpoints_not_edited_by_new_evaluation(setup):
 net,ck,source,old,policy,refs=setup
 files=[HERE.parent/'mentra_e119'/'results'/'seed_1301'/'relationship_memory.pt',
        HERE.parent/'mentra_e121'/'results'/'seed_1301.pt',
        HERE.parent/'mentra_e123'/'results'/'seed_1301.pt']
 hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
 T.scores(net,T.make_batch(329304,20))
 assert hashes==[hashlib.sha256(p.read_bytes()).hexdigest() for p in files]