"""E121 after-training stress controls, not a separate sealed independent exam.
Controls intentionally destroy parts of the query/graph but keep gold labels.
"""
import json,copy,torch,numpy as np
from pathlib import Path
from e121_multihop import (HERE,SharedHop,prepare_source,make_batch,TRAIN_ALIASES,TEST_ALIASES,
                            HOLDOUT_IN_FAMILY,fingerprint)

CACHE={}
def load(seed):
 if seed in CACHE:return CACHE[seed]
 s,prior,prov=prepare_source(seed)
 ck=torch.load(HERE/'results'/f'seed_{seed}.pt',weights_only=True,map_location='cpu')
 assert prov==ck['provenance']
 m=SharedHop();m.load_state_dict(ck['state_dict']);assert fingerprint(m)==ck['fingerprint']
 m.eval().requires_grad_(False)
 CACHE[seed]=(s,m)
 return s,m

def symbolic_exact(case):
 """Strong *explicit algorithm*, given graph rows; used only as baseline.
 The true starting node is 0 in experiment construction, never shown to neural head.
 """
 b=len(case['target']);cur=torch.zeros(b,dtype=torch.long)
 for k in range(case['depth']):
  matches=(case['src']==cur[:,None]) & (case['rel']==case['request'][:,k,None])
  assert torch.all(matches.sum(1)==1)
  cur=case['dst'][torch.arange(b),matches.long().argmax(1)]
 return cur

def run_once(seed,depth=5,n=12,kind='original',batches=8,bs=48,subset='unseen_parent'):
 s,m=load(seed)
 if kind=='random':
  torch.manual_seed(7777+seed);m=SharedHop().eval().requires_grad_(False)
 aliases=TEST_ALIASES if subset=='unseen_parent' else HOLDOUT_IN_FAMILY
 cor=alg=total=0
 for j in range(batches):
  c=make_batch(s,aliases,seed*19907+j*271,bs,depth,n=n)
  assert torch.all(symbolic_exact(c)==c['target'])
  if kind=='wrong_request':
   c['request']=(c['request']+1)%4
  elif kind=='wrong_root':
   c['query']=c['query'].roll(1,0)
  elif kind=='wrong_row_key':
   c['src']=c['src'].roll(5,1)
  elif kind=='wrong_row_value':
   c['dst']=c['dst'].roll(5,1)
  with torch.no_grad():p,_=m(c)
  cor+=int((p.argmax(-1)==c['target']).sum());total+=bs;alg+=bs
 return {'seed':seed,'depth':depth,'nodes':n,'edges':n*4,'ablation':kind,'correct':cor,'total':total,
         'symbolic_correct_on_unmodified_graph':alg,'split':subset}

def main():
 torch.set_num_threads(1)
 cases=[]
 for seed in (1301,1302,1303):
  for depth in (2,3,4,5,6,8,10):
   for n in (12,24,48):cases.append(run_once(seed,depth,n,batches=5))
  for kind in ('random','wrong_request','wrong_root','wrong_row_key','wrong_row_value'):
   cases.append(run_once(seed,5,12,kind,batches=8))
 result={'study':'E121 post-hoc stress and negative controls, NOT an independently sealed exam',
         'cases':cases}
 (HERE/'results'/'controls.json').write_text(json.dumps(result,indent=2))
 print('depth5/12',[(i['seed'],i['correct'],i['total']) for i in cases if i['depth']==5 and i['nodes']==12 and i['ablation']=='original'])
 for n in (12,24,48):
  for d in (4,5,6,8,10):
   s=[x for x in cases if x['nodes']==n and x['depth']==d and x['ablation']=='original']
   print('nodes',n,'depth',d,'accuracy',sum(x['correct'] for x in s),'/',sum(x['total'] for x in s))
 print('ablations',[(x['seed'],x['ablation'],x['correct']) for x in cases if x['ablation']!='original'])
if __name__=='__main__':main()