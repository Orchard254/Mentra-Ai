"""Read-only evaluation of saved E124 trust checkpoints and nonneural controls."""
import json,hashlib,numpy as np, torch
from pathlib import Path
import e124_trust as T
HERE=Path(__file__).resolve().parent

def run():
 torch.set_num_threads(1)
 data={'setup':{'models':'E124 learned source-trust models; frozen E119-E123 parents','source_history_labels':'past verified reports only; current truth never exposed to model', 'test_note':'new random sources and independent sampled facts; same generative family as training','primary_metric':'utility +1 true answer, -3 wrong answer, +0.1 abstain; thresholds chosen separately on dev for fair controls','num_generative_seeds':3}, 'runs':[]}
 keys=['E124_learned','independent_vote_naive','dedup_majority','dedup_reliability_beta','oracle_latent_p_not_available_to_model']
 for seed in T.SEEDS:
  net,ck=T.load(seed)
  dev=T.make_batch(seed*137+79,2500)
  devpred={'E124_learned':T.scores(net,dev),'independent_vote_naive':T.raw_vote_p(dev),'dedup_majority':T.dedup_majority_p(dev),'dedup_reliability_beta':T.empirical_p(dev),'oracle_latent_p_not_available_to_model':T.true_p_oracle(dev)}
  thresholds={k:T.choose_threshold(v,dev.target) for k,v in devpred.items()}
  # Locked threshold for E124 from original dev selection; controls get own dev thresholds.
  assert thresholds['E124_learned']==ck['threshold']
  tests=[('main',seed*201+100009,3200,'standard',False,(10,40)),
         ('heavy_duplicate',seed*207+100103,2200,'heavy_copy',False,(10,40)),
         ('five_independent_origins',seed*211+100151,2000,'standard',True,(10,40)),
         ('short_history',seed*223+100207,2200,'standard',False,(3,7))]
  row=dict(seed=seed,params=sum(x.numel() for x in net.parameters()),fingerprint=ck['fingerprint'],checkpoint_sha256=hashlib.sha256((HERE/'results'/f'seed_{seed}_trust.pt').read_bytes()).hexdigest(),thresholds=thresholds,tests={})
  for name,subseed,count,kind,allow5,history in tests:
   b=T.make_batch(subseed,count,kind,allow5,history)
   ps={'E124_learned':T.scores(net,b),'independent_vote_naive':T.raw_vote_p(b),'dedup_majority':T.dedup_majority_p(b),'dedup_reliability_beta':T.empirical_p(b),'oracle_latent_p_not_available_to_model':T.true_p_oracle(b)}
   group=dict(n=count,metrics={k:T.metrics(v,b.target,thresholds[k]) for k,v in ps.items()},examples=[])
   # Expose safely inspectable actual claims for first 3, no gold at inference.
   for i in range(3):
    ex=b.examples[i];group['examples'].append(dict(gold=ex['truth'],reports=ex['reports'],observed_history=[dict(success=g['history_hits'],total=g['history_n'],origin=g['source_id'],copies=g['copies']) for g in ex['origins']],p_estimated=round(float(ps['E124_learned'][i]),5),p_empirical=round(float(ps['dedup_reliability_beta'][i]),5)))
   row['tests'][name]=group
  row['history_update']=T.history_reversal_probe(net,ck['threshold'],seed*227+100301,n=300)
  print('seed',seed,'thresholds',thresholds,flush=True)
  for name,v in row['tests'].items():
   print(name,*(f'{k}:u={v["metrics"][k]["utility"]} brier={v["metrics"][k]["brier"]} harm={v["metrics"][k]["wrong"]}' for k in keys[:4]),flush=True)
  data['runs'].append(row)
 (HERE/'results'/'eval.json').write_text(json.dumps(data,indent=2))
 return data

if __name__=='__main__':run()