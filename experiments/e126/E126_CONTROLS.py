"""E126 post-training controls: unsupervised empirical pair-likelihood + ablations.

Controls do not train or tune with true hidden source groups. They are added
post hoc and are NOT an independently preregistered holdout.
"""
from __future__ import annotations
import json, sys, math
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import e126_unsupervised as E
import e125_hidden_copies as P
import e124_trust as T


def unsupervised_likelihood_clusters(cases,epsilon=.06,threshold=.50):
    """Nonneural unsupervised q: maximize current historical predictive likelihood.
    Both expert likelihoods are predetermined, and q grid is fixed. This is
    an intentionally strong *label-free* alternative to E126's learned q.
    """
    out=[]; values=np.linspace(0,1,81,dtype=np.float64)
    for c in cases:
        err=(c.historical!=c.verified[None,:]).astype(np.float64)
        h=err.shape[1];n=err.shape[0]
        links=[];pairs=[]
        for a in range(n):
          for b in range(a+1,n):
            ll=0
            for target,source in ((b,a),(a,b)):
                v=err[target]; w=err[source]
                baseline=(v.sum()+1)/(h+2)
                copied=epsilon+(1-2*epsilon)*w
                probs=values[:,None]*copied[None,:]+(1-values[:,None])*baseline
                probs=np.clip(probs,1e-6,1-1e-6)
                current=(v[None,:]*np.log(probs)+(1-v[None,:])*np.log1p(-probs)).sum(axis=1)
                ll=ll+current
            q=float(values[np.argmax(ll)])
            links.append(q>=threshold);pairs.append((a,b))
        out.append(P.cluster(n,pairs,links))
    return out


def ablations(seed,n=250):
    rng=np.random.default_rng(seed*125+37)
    model,_=E.load(seed)
    cases=P.networks(seed*751+17,n)
    original,_=E.grouping(cases,model)
    shuffled=[];masked=[];random_groups=[]
    torch.manual_seed(seed+134000)
    untrained=E.DependenceNet();untrained.eval()
    with torch.no_grad():
      for net in cases:
        f,pairs=E.sym_features(net.historical,net.verified)
        newtruth=net.verified.copy();rng.shuffle(newtruth)
        ff,_=E.sym_features(net.historical,newtruth)
        p=model(torch.from_numpy(ff)).numpy()
        shuffled.append(P.cluster(len(net.current),pairs,p>=.5))
        # Erase history of coincident errors; retain raw agreement and
        # individual reliability. Distribution shift, diagnostic only.
        missing=f.copy();missing[:,1:4]=0;missing[:,6:8]=0;missing[:,11]=0
        p=model(torch.from_numpy(missing)).numpy()
        masked.append(P.cluster(len(net.current),pairs,p>=.5))
        p=untrained(torch.from_numpy(f)).numpy()
        random_groups.append(P.cluster(len(net.current),pairs,p>=.5))
    em=unsupervised_likelihood_clusters(cases)
    outputs={
     'ordinary':original['unsupervised'],
     'shuffled_historic_verified_outcomes':shuffled,
     'remove_correlated_error_features':masked,
     'untrained_random':random_groups,
     'nonneural_label_free_likelihood':em}
    out={name:{'exact':E.exact_groups(cases,groups),'pair':E.pair_f1(cases,groups)} for name,groups in outputs.items()}
    out['seed']=seed;out['n']=n;out['disclosure']='Post-hoc interventions, same synthetic family; dependence can be driven by shared shocks'
    return out


def comparative(seed,n=300):
    model,_=E.load(seed);sup,supck=P.load(seed);trust,_=T.load(seed)
    out={'seed':seed,'tests':{}}
    cfgs={'main':dict(n=5,H=48,confound=.06,fidelity=(.90,.985)),
          'short':dict(n=5,H=16,confound=.06,fidelity=(.90,.985)),
          'weak':dict(n=5,H=48,confound=.06,fidelity=(.75,.88)),
          'confounded':dict(n=5,H=48,confound=.25,fidelity=(.90,.985))}
    dev=P.networks(seed*743+111,420);devg,_=E.grouping(dev,model,sup,supck)
    devg['nonneural_label_free_likelihood']=unsupervised_likelihood_clusters(dev)
    ydev=np.array([a.gold for a in dev])
    ts={method:T.choose_threshold(P.scored_e124(trust,dev,g),ydev) for method,g in devg.items()}
    for j,(name,cfg) in enumerate(cfgs.items()):
        cases=P.networks(seed*751+17+j*107,n,**cfg)
        methods,_=E.grouping(cases,model,sup,supck,2.6/math.sqrt(cfg['H']))
        methods['nonneural_label_free_likelihood']=unsupervised_likelihood_clusters(cases)
        y=np.array([c.gold for c in cases]);o={}
        for method,groups in methods.items():
            p=P.scored_e124(trust,cases,groups)
            o[method]={'complete_groups':E.exact_groups(cases,groups),'decision':T.metrics(p,y,ts[method])}
        out['tests'][name]=o
    return out


def run():
    torch.set_num_threads(1)
    output={'ablation':[],'comparison':[],'disclaimer':'Tests and fixed likelihood control were chosen post-hoc after training E126, not preregistered.'}
    for seed in E.SEEDS:
        output['ablation'].append(ablations(seed,250))
        output['comparison'].append(comparative(seed,300))
        print('control',seed,[(k,v['exact']) for k,v in output['ablation'][-1].items() if isinstance(v,dict)],flush=True)
        for name,methods in output['comparison'][-1]['tests'].items():
            print(' ',name,[(k,x['complete_groups']) for k,x in methods.items()],flush=True)
    (HERE/'results'/'controls.json').write_text(json.dumps(output,indent=2))
    return output

if __name__=='__main__':run()