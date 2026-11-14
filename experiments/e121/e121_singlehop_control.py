"""Strong matched control: train E121 scorer on ONLY one-hop answers.
Architecture still repeats learned scorer at inference; tests whether E121's
2-/3-hop training was necessary for long-path success. Uses same parameter
count, optimizer, 650 updates, and per-seed frozen E119 sources.
"""
import copy,json,torch,numpy as np
from pathlib import Path
from e121_multihop import (HERE, SharedHop,prepare_source,make_batch,evaluate,loss_fn,
                            TRAIN_ALIASES, DEV_ALIASES,TEST_ALIASES, fingerprint)

def train_one(seed,steps=650,bs=48):
 torch.set_num_threads(1)
 source,prior,provenance=prepare_source(seed)
 old=fingerprint(source['memory']);oldtyp=fingerprint(source['type'])
 torch.manual_seed(seed+12100)
 model=SharedHop();opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=1e-4)
 rng=np.random.default_rng(seed+121110);best_score=-1;best=None;beststep=0
 for step in range(1,steps+1):
  case=make_batch(source,TRAIN_ALIASES,int(rng.integers(0,2**31-1)),bs,1)
  p,_=model(case)
  loss=loss_fn(p,case['target'])
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  if step%50==0:
   d=evaluate(model,source,DEV_ALIASES,1,seed*351+step,3)
   score=d[0]/d[1]
   if score>best_score:best=copy.deepcopy(model.state_dict());beststep=step;best_score=score
 model.load_state_dict(best);model.eval().requires_grad_(False)
 assert fingerprint(source['memory'])==old and fingerprint(source['type'])==oldtyp
 assert fingerprint(prior)==provenance['e120_fingerprint']
 out={}
 for depth in (1,2,3,4,5,8,10):
  a,b=evaluate(model,source,TEST_ALIASES,depth,seed*203+depth,8)
  out[str(depth)]=dict(correct=a,total=b)
 result=dict(seed=seed,params=sum(x.numel() for x in model.parameters()),training_depths=[1],
             steps=steps,beststep=beststep,dev_accuracy=best_score,heldout=out,
             saved_fingerprint=fingerprint(model),frozen_parents=True)
 torch.save(dict(state_dict=model.state_dict(),fingerprint=fingerprint(model),seed=seed,training_depths=(1,)),HERE/'results'/f'seed_{seed}_onehop.pt')
 return result
if __name__=='__main__':
 rows=[train_one(s) for s in (1301,1302,1303)]
 (HERE/'results'/'onehop_control.json').write_text(json.dumps({'caveat':'posthoc matched-control; shared-hop architecture hardcodes recurrence','runs':rows},indent=2))
 for x in rows:print(x['seed'],'development',x['dev_accuracy'],'depth4',x['heldout']['4'],'depth10',x['heldout']['10'],flush=True)