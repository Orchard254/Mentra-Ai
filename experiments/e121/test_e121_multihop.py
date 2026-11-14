"""Focused E121 local research tests; not an official Mentra Academy gate."""
import copy,hashlib,pytest,torch
from e121_multihop import (HERE,SharedHop,prepare_source,make_batch,TRAIN_ALIASES,
                            DEV_ALIASES,TEST_ALIASES,HOLDOUT_IN_FAMILY,
                            fingerprint,REL_NAMES,loss_fn)
from e121_controls import symbolic_exact
from e121_predict import predict

def test_relation_names_and_alias_split():
 assert len(REL_NAMES)==4 and len(set(REL_NAMES))==4
 assert set(TRAIN_ALIASES).isdisjoint(TEST_ALIASES)
 assert set(DEV_ALIASES).isdisjoint(TRAIN_ALIASES)
 assert set(HOLDOUT_IN_FAMILY).isdisjoint(TRAIN_ALIASES)
 assert all(len(a)>0 for a in TEST_ALIASES)

def test_original_sources_restored_and_frozen():
 for seed in (1301,1302,1303):
  source,old,provenance=prepare_source(seed)
  assert provenance['e120_fingerprint']==fingerprint(old)
  assert all(not p.requires_grad for m in (source['memory'],source['type'],old) for p in m.parameters())

def test_synthetic_truth_is_exact_without_neural_model():
 s,_,_=prepare_source(1301)
 for n in (12,24,48):
  for d in (2,3,5,10):
   x=make_batch(s,TEST_ALIASES,n*123+d,8,d,n=n)
   assert torch.equal(symbolic_exact(x),x['target'])
   assert x['request'].max()<4 and x['src'].max()<n

def test_genuine_optimizer_updates_new_model_only():
 s,old,_=prepare_source(1301)
 before=(fingerprint(s['memory']),fingerprint(s['type']),fingerprint(old))
 torch.manual_seed(887)
 m=SharedHop();initial=fingerprint(m)
 optim=torch.optim.AdamW(m.parameters(),lr=.006)
 c=make_batch(s,TRAIN_ALIASES,567,24,2)
 probs,_=m(c);loss=loss_fn(probs,c['target']);optim.zero_grad();loss.backward();optim.step()
 assert fingerprint(m)!=initial
 assert before==(fingerprint(s['memory']),fingerprint(s['type']),fingerprint(old))

def test_saved_checkpoints_reload_with_fingerprint():
 for seed in (1301,1302,1303):
  s,p,prov=prepare_source(seed)
  ck=torch.load(HERE/'results'/f'seed_{seed}.pt',weights_only=True)
  assert ck['provenance']==prov
  m=SharedHop();m.load_state_dict(ck['state_dict'])
  assert fingerprint(m)==ck['fingerprint']
  assert all(not v.requires_grad for v in p.parameters())

def test_same_predictions_when_teacher_target_changed():
 s,_,_=prepare_source(1301)
 ck=torch.load(HERE/'results'/'seed_1301.pt',weights_only=True)
 m=SharedHop();m.load_state_dict(ck['state_dict']);m.eval()
 x=make_batch(s,TEST_ALIASES,998,12,5)
 with torch.no_grad():original,_=m(x)
 x['target']=torch.remainder(x['target']+1,x['nodevec'].shape[1])
 with torch.no_grad():modified,_=m(x)
 assert torch.equal(original,modified)

def test_heldout_long_path_and_more_edges():
 for seed in (1301,1302,1303):
  s,_,_=prepare_source(seed)
  ck=torch.load(HERE/'results'/f'seed_{seed}.pt',weights_only=True)
  m=SharedHop();m.load_state_dict(ck['state_dict']);m.eval()
  for d,n in ((4,12),(5,24),(10,48)):
   b=make_batch(s,TEST_ALIASES,seed*1000+d+n,64,d,n=n)
   with torch.no_grad():p,_=m(b)
   assert int((p.argmax(1)==b['target']).sum())>=63

def test_random_weights_do_worse_than_trained():
 s,_,_=prepare_source(1301)
 b=make_batch(s,TEST_ALIASES,239,48,5,n=24)
 trained=SharedHop();saved=torch.load(HERE/'results'/'seed_1301.pt',weights_only=True);trained.load_state_dict(saved['state_dict'])
 torch.manual_seed(123);random=SharedHop()
 with torch.no_grad():
  p,_=trained(b);q,_=random(b)
 assert (p.argmax(1)==b['target']).sum()>(q.argmax(1)==b['target']).sum()

def test_incorrect_relation_request_reduces_accuracy():
 s,_,_=prepare_source(1302)
 b=make_batch(s,TEST_ALIASES,9887,48,5,n=24)
 m=SharedHop();m.load_state_dict(torch.load(HERE/'results'/'seed_1302.pt',weights_only=True)['state_dict'])
 with torch.no_grad():base,_=m(b)
 wrong=copy.copy(b);wrong['request']=(b['request']+1)%4
 with torch.no_grad():altered,_=m(wrong)
 assert int((base.argmax(1)==b['target']).sum())>int((altered.argmax(1)==b['target']).sum())

def test_mismatched_graph_keys_degrades_accuracy():
 s,_,_=prepare_source(1303)
 b=make_batch(s,TEST_ALIASES,111,64,4,n=24)
 m=SharedHop();m.load_state_dict(torch.load(HERE/'results'/'seed_1303.pt',weights_only=True)['state_dict'])
 with torch.no_grad():p,_=m(b)
 changed=copy.copy(b);changed['src']=b['src'].roll(13,1)
 with torch.no_grad():q,_=m(changed)
 assert (p.argmax(1)==b['target']).sum()>(q.argmax(1)==b['target']).sum()

def test_cli_real_loaded_frozen_lineage():
 v=predict('salmon',['part','uses','action','located_in'],seed=1301,graph_seed=42,nodes=48)
 assert v['correct'] and v['symbolic_checks']
 assert v['expected_synthetic_node']=='node_33'

def test_refuses_unknown_alias_and_overlong_depth():
 with pytest.raises(ValueError):predict('completely_unseen_new_word',['part'],seed=1301)
 with pytest.raises(ValueError):predict('salmon',['part']*11,seed=1301)

def test_checkpoint_tampering_rejected_by_fingerprint():
 ck=torch.load(HERE/'results'/'seed_1301.pt',weights_only=True)
 m=SharedHop();m.load_state_dict(ck['state_dict'])
 with torch.no_grad():next(m.parameters()).flatten()[0].add_(0.0001)
 assert fingerprint(m)!=ck['fingerprint']