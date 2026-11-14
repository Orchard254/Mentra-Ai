"""Nonneural label-free controls and post-hoc threshold sensitivity for E127.
Predeclared before running this control: lag 0/1/2, 0.90 copy expert,
large-event common-shock exclusion, Bayes-factor cutoff 5. No group labels fit.
"""
from __future__ import annotations
import json,sys,math
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'mentra_e126'),str(ROOT/'mentra_e125')]
from e127_world import networks
import e127_temporal as M
import e126_unsupervised as E
import e125_hidden_copies as P

def no_label_lag_bayes(case,cutoff=5.0,exclude_shock=True):
    hist=np.asarray(case.historical);verified=np.asarray(case.verified);n,H=hist.shape
    errors=(hist!=verified[None,:]).astype(np.float32)
    common=(errors.mean(axis=0)>=.8)
    # Precompute target reliability for all reporters with cumulative sums.
    indices=np.arange(H)
    lo=np.maximum(0,indices-20)
    recent=[]
    for j in range(n):
        good=(hist[j]==verified).astype(np.float64)
        cum=np.concatenate(([0.],np.cumsum(good)))
        recent.append((cum[indices]-cum[lo]+2)/(indices-lo+4))
    pairs=[];flags=[];strengths=[]
    for a in range(n):
        for b in range(a+1,n):
            q=[]
            for src,dst in ((a,b),(b,a)):
                # Fixed self-estimated target success probability (source labels absent).
                success=recent[dst]
                for lag in (0,1,2):
                    t=np.arange(max(lag,6),H)
                    if exclude_shock:t=t[~common[t]]
                    if len(t)<10:
                        q.append(-999.);continue
                    # marginal source B answer probability under independent source
                    base=np.where(hist[dst,t]==verified[t],success[t],1-success[t])
                    # copying lagged source A, 90% fidelity assumed; no latent lag read
                    cp=np.where(hist[dst,t]==hist[src,t-lag],.90,.10)
                    # joint evidence score vs independence, same time-aligned verified events
                    # log BF can be high under occasional shared events, even if no copying
                    q.append(float(np.log(cp.clip(1e-5,1)).sum()-np.log(base.clip(1e-5,1)).sum()))
            strength=max(q)
            strengths.append(strength)
            pairs.append((a,b));flags.append(strength>cutoff)
    return P.cluster(n,pairs,flags),np.asarray(strengths)

def run(n=180):
    torch.set_num_threads(1)
    summary={'spec':'Label-free temporal maximum lag Bayes factor; fixed threshold log BF>5; excludes episodes >=80% wrong. Controls conducted after E127 initial scores.',
             'runs':[]}
    for seed in M.SEEDS:
        model,ck=M.load(seed)
        out={'seed':seed,'tests':{}}
        for j,mode in enumerate(M.MODES):
            cases=networks(seed*327+71+103*j,n,mode,H=80)
            methods={'lag_bayes':[],'lag_bayes_no_shock_exclusion':[],
                     'E127_q50':[],'E127_q70':[],'E127_q90':[],'independent':[]}
            for c in cases:
                x,_=no_label_lag_bayes(c,exclude_shock=True)
                y,_=no_label_lag_bayes(c,exclude_shock=False)
                methods['lag_bayes'].append(x)
                methods['lag_bayes_no_shock_exclusion'].append(y)
                # Compute learned pair logits once, reuse for threshold-sensitivity controls.
                from e127_temporal import observed_features
                X=[];directions=[]
                for a in range(len(c.current)):
                    for b in range(len(c.current)):
                        if a!=b:
                            X.append(observed_features(c.historical,c.verified,a,b));directions.append((a,b))
                with torch.no_grad(): pred=model(torch.from_numpy(np.stack(X))).numpy()
                dir_scores={(a,b):float(1-w[0]) for (a,b),w in zip(directions,pred)}
                pairs=[(a,b) for a in range(len(c.current)) for b in range(a+1,len(c.current))]
                scores=[max(dir_scores[a,b],dir_scores[b,a]) for a,b in pairs]
                for t,k in ((.5,'E127_q50'),(.7,'E127_q70'),(.9,'E127_q90')):
                    methods[k].append(P.cluster(len(c.current),pairs,np.asarray(scores)>=t))
                methods['independent'].append(list(range(len(c.current))))
            out['tests'][mode]={k:{'correct':E.exact_groups(cases,v),'n':len(cases),
                 'pair_f1':E.pair_f1(cases,v)['f1']} for k,v in methods.items()}
            print('controls',seed,mode,[(k,x['correct']) for k,x in out['tests'][mode].items()],flush=True)
        summary['runs'].append(out)
    (HERE/'results'/'controls.json').write_text(json.dumps(summary,indent=2))
    return summary
if __name__=='__main__':run()