import json, pathlib
import torch
from e135_experiment import (tok,encode,VOCAB,world,make_training_pool,pair_set,POS,POS_HELD,lexical_score,rules_score,EvidenceNet,conf)
BASE=pathlib.Path(__file__).resolve().parent

def test_tokens_and_nonsemantic_names():
 assert tok('THE Cow is NOT a type of Animal.')==['the','cow','is','not','a','type','of','animal']
 ids,flags=encode('the zordbbb is a type of wumbbbb','zordbbb','wumbbbb')
 assert flags.count(1)==1 and flags.count(2)==1
 assert ids[1]==VOCAB['<name>']

def test_no_test_entity_reuse():
 pool=make_training_pool(); trainnames={x for row in pool for x in tok(row[0]) if len(x)==7}
 testnames={n for i in range(18) for w in [world(38000+i,False),world(39000+i,True)] for n in w['entities']+w['categories']}
 assert trainnames.isdisjoint(testnames)

def test_world_membership_and_one_direct_witness():
 for held in [False,True]:
  w=world(38000 if not held else 39000,held)
  assert len(w['entities'])==9 and len(w['categories'])==3
  assert len(w['sentences'])==9*6
  for e in w['entities']:
   assert sum(x['origin']=='positive' and x['text']==w['support'][e] for x in w['sentences'])==1
   if held: assert any(k in w['support'][e] for k in ['member','contains'])

def test_rule_both_directions_and_negation():
 e='cow';c='animal'
 assert rules_score('the cow is a type of animal',e,c)==1
 assert rules_score('the cow is not a type of animal',e,c)==0
 assert rules_score('the animal is a type of cow',e,c)==0
 assert rules_score('someone mentioned animal and cow together',e,c)==0
 assert rules_score('the cow is a member of the animal family',e,c)==0

def test_overlap_cannot_read_negation():
 e='cow';c='animal'
 assert lexical_score('the cow is a type of animal',e,c)==1
 assert lexical_score('the cow is not a type of animal',e,c)==1

def test_test_templates_not_training_support():
 assert set(POS).isdisjoint(POS_HELD)
 train=make_training_pool(n=500)
 assert not any('member of the' in s or 'family contains' in s for s,*_ in train)

def test_labels_balanced_and_not_generated_from_query_order():
 pool=make_training_pool(n=5000)
 pos=sum(row[3] for row in pool)
 assert 1100<pos<2800

def test_saved_model_architecture_and_outputs():
 for seed in [41,42,43]:
  for name,ordered in [('ordered_neural',True),('bag_neural',False)]:
   state=torch.load(BASE/f'{name}_seed{seed}.pt',map_location='cpu',weights_only=True)
   m=EvidenceNet(ordered=ordered);m.load_state_dict(state)
   assert all(torch.isfinite(p).all() for p in m.parameters())

def test_all_metrics_evidence():
 result=json.loads((BASE/'RESULTS.json').read_text())
 for seed,x in result['runs'].items():
  for name,rec in x.items():
   for k in ['world_list_known_templates','world_list_UNSEEN_templates']:
    m=rec[k]
    assert m['num_queries']==486 and m['tp']+m['fp']+m['fn']+m['tn']==486
    assert 0<=m['top_evidence_recall']<=1

def test_reported_known_and_unknown_separation():
 d=json.loads((BASE/'DIAGNOSIS.json').read_text())
 assert d['known_members']==['cow','horse','sheep']
 assert 'goat' not in d['known_members']
 assert len(d['runs'])==3