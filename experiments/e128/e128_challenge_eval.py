"""Post-hoc, separately implemented stress generator for saved E128 checkpoints."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from e128_intervention import HERE,SEEDS,load,predicted,classical_randomization,direction_metric
from e128_controls import bayes_direction
from e128_challenge_world import challenge,CONDITIONS

def run(seed,n=90):
    model,_=load(seed);res={'seed':seed,'generator':'different source code, authored after initial results, not externally sealed','conditions':{}}
    for k,mode in enumerate(CONDITIONS):
        rng=np.random.default_rng(seed*951+267001+k*211)
        metrics={name:{'tp':0,'fp':0,'fn':0,'tn':0,'exact_directed_network':0,'correct_lag_given_detected_true_edge':0,'detected_true_edges_for_lag':0}
                 for name in ('E128_neural','binomial_randomization','posthoc_bayes')}
        failures=[]
        for i in range(n):
            case=challenge(rng,mode)
            pairs,q,pred,lag=predicted(model,case)
            _,test,tlags,_=classical_randomization(case)
            _,bay,bags,_=bayes_direction(case)
            for name,predicted_edges,estimated_lag in [('E128_neural',pred,lag),('binomial_randomization',test,tlags),('posthoc_bayes',bay,bags)]:
                met=direction_metric(case,pairs,predicted_edges,estimated_lag)
                for key,val in met.items():metrics[name][key]=metrics[name].get(key,0)+val
            if not direction_metric(case,pairs,pred)['exact_directed_network'] and len(failures)<3:
                failures.append({'case':i,'true_edges':[[int(a),int(b),int(case.lags[b])] for a,b in pairs if case.parents[b]==a],
                                 'pred_edges':[[int(a),int(b),int(l)] for (a,b),yes,l in zip(pairs,pred,lag) if yes]})
        res['conditions'][mode]={'n':n,'metrics':metrics,'failure_examples':failures}
        print('new-generator',seed,mode,{name:data['exact_directed_network'] for name,data in metrics.items()},'/',n,flush=True)
    return res

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=1301);p.add_argument('--n',type=int,default=90)
    a=p.parse_args();d=run(a.seed,a.n)
    (HERE/'results'/f'challenge_{a.seed}.json').write_text(json.dumps(d,indent=2))