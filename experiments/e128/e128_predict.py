"""Run actual saved E128 model on a new intervention network. Hidden graph only with --audit."""
from __future__ import annotations
import argparse,json
import numpy as np
from e128_intervention import load,world,predicted,classical_randomization,ordered_pairs
from e128_challenge_world import challenge,CONDITIONS

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,choices=[1301,1302,1303],default=1301)
    p.add_argument('--generator',choices=['primary','challenge'],default='primary')
    p.add_argument('--mode',default='delayed')
    p.add_argument('--episode',type=int,default=17)
    p.add_argument('--audit',action='store_true',help='Show hidden simulator truth only after model prediction')
    args=p.parse_args()
    if args.generator=='challenge' and args.mode not in CONDITIONS:p.error(f'challenge modes: {CONDITIONS}')
    if args.generator=='primary' and args.mode not in ('instant','delayed','drift','shared_shock','combined','no_copy','leak'):p.error('unknown primary mode')
    rng=np.random.default_rng(args.seed*883+int(args.episode)*17+714)
    w=challenge(rng,args.mode) if args.generator=='challenge' else world(rng,args.mode)
    model,ck=load(args.seed)
    pairs,q,pred,lag=predicted(model,w)
    _,stat,statlag,ps=classical_randomization(w)
    probes=[{'source':int(w.probes[t]),'canary':int(w.canaries[t]),'event':int(t)} for t in np.where(w.probes>=0)[0][:8]]
    out={'seed':args.seed,'saved_model_fingerprint':ck['fingerprint'],'generator':args.generator,'mode':args.mode,
         'historically_verified_event_count':len(w.verified),'num_randomized_probes':int((w.probes>=0).sum()),
         'observed_probe_examples':probes,
         'neural_predicted_direct_edges':[{'from':int(a),'to':int(b),'lag':int(t),'link_confidence':round(float(1-z[0]),4)} for (a,b),yes,t,z in zip(pairs,pred,lag,q) if yes],
         'statistical_predicted_direct_edges':[{'from':int(a),'to':int(b),'lag':int(t),'familywise_p':round(float(p),7)} for (a,b),yes,t,p in zip(pairs,stat,statlag,ps) if yes],
         'interpretation':'synthetic reporter-index influence, not real-world causal attribution'}
    if args.audit:
        out['hidden_truth_after_inference_only']={'actual_direct_edges':[{'from':int(parent),'to':int(b),'lag':int(w.lags[b])} for b,parent in enumerate(w.parents) if parent>=0],
            'contaminated_probe_count':int((w.leaks>=0).sum())}
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()