"""Post-hoc paired comparison, NOT external blind examination."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import torch
import e126_unsupervised as E
import E126_CONTROLS as C
import e125_hidden_copies as P
import e124_trust as T
HERE=Path(__file__).resolve().parent

def bootstrap(delta,reps=1500,seed=1):
    d=np.asarray(delta,np.float64);rng=np.random.default_rng(seed)
    out=np.empty(reps)
    for k in range(reps):out[k]=float(d[rng.integers(0,len(d),len(d))].mean())
    return {'mean':round(float(d.mean()),5),'lower95':round(float(np.quantile(out,.025)),5),
            'upper95':round(float(np.quantile(out,.975)),5), 'n':len(d)}

def one(seed,kind,n):
    cfg={
       'main':dict(n=5,H=48,confound=.06,fidelity=(.90,.985)),
       'short':dict(n=5,H=16,confound=.06,fidelity=(.90,.985)),
       'weak':dict(n=5,H=48,confound=.06,fidelity=(.75,.88)),
       'confounded':dict(n=5,H=48,confound=.25,fidelity=(.90,.985))}[kind]
    idx={'main':0,'short':1,'weak':2,'confounded':3}[kind]
    m,_=E.load(seed);sup,sp=P.load(seed);trust,_=T.load(seed)
    dev=P.networks(seed*743+111,420);dgroups,_=E.grouping(dev,m,sup,sp)
    dgroups['likelihood']=C.unsupervised_likelihood_clusters(dev)
    ydev=np.asarray([a.gold for a in dev]); ts={}
    for key,g in dgroups.items(): ts[key]=T.choose_threshold(P.scored_e124(trust,dev,g),ydev)
    cases=P.networks(seed*751+17+107*idx,n,**cfg)
    groups,_=E.grouping(cases,m,sup,sp,2.6/math.sqrt(cfg['H']))
    groups['likelihood']=C.unsupervised_likelihood_clusters(cases)
    y=np.asarray([a.gold for a in cases]);out={}
    for k,gr in groups.items():
        exact=np.asarray([int(all((ids[a]==ids[b])==(c.roots[a]==c.roots[b]) for a in range(cfg['n']) for b in range(a+1,cfg['n']))) for c,ids in zip(cases,gr)],dtype=np.float32)
        prob=P.scored_e124(trust,cases,gr);u=E.selective_scores(prob,y,ts[k])
        out[k]={'exact':exact,'utility':u}
    return out

def main():
    torch.set_num_threads(1)
    res={'protocol':'Post-hoc conditional bootstrap, synthetic tests; not sealed; three model seed uncertainty not covered','tests':{}}
    for kind in ['main','short','weak','confounded']:
        allcases=[one(seed,kind,350) for seed in E.SEEDS]
        methods=allcases[0].keys(); x={key:{measure:np.concatenate([a[key][measure] for a in allcases]) for measure in ('exact','utility')} for key in methods}
        v={'n':len(x['unsupervised']['exact']),'methods':{},'contrasts':{}}
        for key,y in x.items():v['methods'][key]={measure:round(float(a.mean()),5) for measure,a in y.items()}
        for benchmark in ['label_free_residual','likelihood','e125_supervised','naive','gold_oracle']:
            v['contrasts']['e126_minus_'+benchmark]={measure:bootstrap(x['unsupervised'][measure]-x[benchmark][measure],seed=126+len(kind)+len(benchmark)+len(measure)) for measure in ('exact','utility')}
        res['tests'][kind]=v
        print(kind,'methods',v['methods'],flush=True)
        print('  E126-vs-likelihood',v['contrasts']['e126_minus_likelihood'],flush=True)
        print('  E126-vs-supervised E125',v['contrasts']['e126_minus_e125_supervised'],flush=True)
    (HERE/'results'/'paired.json').write_text(json.dumps(res,indent=2))
    return res
if __name__=='__main__':main()