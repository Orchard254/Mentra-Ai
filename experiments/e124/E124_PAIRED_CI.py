"""Paired uncertainty (heldout episodes, fixed trained models and dev thresholds).

No test-set hyperparameter tuning. Bootstrap is conditional on the three
chosen random checkpoints, not proof of general model/architecture ranking.
"""
import json,numpy as np
from pathlib import Path
import e124_trust as T
ROOT=Path(__file__).resolve().parent
SPECS={'main':(201,100009,3200,'standard',False,(10,40)),
       'heavy_duplicate':(207,100103,2200,'heavy_copy',False,(10,40)),
       'five_independent_origins':(211,100151,2000,'standard',True,(10,40)),
       'short_history':(223,100207,2200,'standard',False,(3,7))}
def utility_per(p,y,t):
 accepted=(p>=t)|(p<=1-t);correct=(p>=.5)==y
 return np.where(~accepted,.1,np.where(correct,1.,-3.))
def run():
 base=json.load(open(ROOT/'results'/'eval.json'));res={};rng=np.random.default_rng(124999)
 for name,(mult,offset,n,kind,allow5,history) in SPECS.items():
  deltas=[]
  for run in base['runs']:
   seed=run['seed'];net,_=T.load(seed)
   b=T.make_batch(seed*mult+offset,n,kind,allow5,history)
   neural=T.scores(net,b);beta=T.empirical_p(b)
   a=utility_per(neural,b.target,run['thresholds']['E124_learned'])
   c=utility_per(beta,b.target,run['thresholds']['dedup_reliability_beta'])
   deltas.append(a-c)
  d=np.concatenate(deltas);idx=rng.integers(0,len(d),size=(2000,len(d)))
  # memory 2000*9600~155MB acceptable
  draws=d[idx].mean(1)
  res[name]=dict(n=len(d),mean_delta=round(float(d.mean()),5),paired_bootstrap_95pct=[round(float(v),5) for v in np.quantile(draws,[.025,.975])],
   bootstrap_seeds=2000,conditioning='fixed trained three seeds; episodes treated as independent; same generated cases evaluated by both methods')
  print(name,res[name],flush=True)
 (ROOT/'results'/'paired_bootstrap.json').write_text(json.dumps(res,indent=2))
 return res
if __name__=='__main__':run()