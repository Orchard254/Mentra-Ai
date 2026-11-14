"""Post-hoc tests of E125 historical evidence dependence and utility differences.
Research-only controls; fixed saved weights and DEV-chosen thresholds.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import e125_hidden_copies as E
import e124_trust as T

def conditional_bootstrap(d,nrep=1500,seed=125):
    rng=np.random.default_rng(seed);a=np.asarray(d,float)
    inds=rng.integers(0,len(a),size=(nrep,len(a)))
    means=a[inds].mean(axis=1)
    return {'mean':round(float(a.mean()),6),'p025':round(float(np.quantile(means,.025)),6),'p975':round(float(np.quantile(means,.975)),6),
            'qualifier':'Conditional on 3 chosen seeds, synthetic generator, test sets; post-hoc, not independent confirmation'}

def score_each(p,y,t):
    answered=(p>=t)|(p<=1-t)
    right=(p>=.5)==y
    return np.where(answered,np.where(right,1,-3),.1).astype(float)

def matched(seed,kind,n=500):
    model,ck=E.load(seed);old,oldck=T.load(seed)
    opts={'main':dict(H=48,confound=.06,fidelity=(.90,.985)),
          'weak_copies':dict(H=48,confound=.06,fidelity=(.75,.88)),
          'confounded':dict(H=48,confound=.25,fidelity=(.90,.985)),
          'short_history':dict(H=16,confound=.06,fidelity=(.90,.985))}
    cfg=opts[kind]
    cases=E.networks(seed*239+17+{'main':0,'short_history':207,'weak_copies':311,'confounded':409}[kind],n,**cfg)
    dev=E.networks(seed*233+7,500)
    methods,_,_=E.method_groups(cases,model,ck['threshold'],ck['baselines'])
    dmethods,_,_=E.method_groups(dev,model,ck['threshold'],ck['baselines'])
    y=np.array([int(q.gold) for q in cases]);yd=np.array([int(q.gold) for q in dev])
    scores={}
    for key in ('neural','agreement','residual','naive','oracle'):
        probs=E.scored_e124(old,cases,methods[key]);dp=E.scored_e124(old,dev,dmethods[key]);t=T.choose_threshold(dp,yd)
        scores[key]=score_each(probs,y,t)
    return scores

def dependence(seed,networks_n=400):
    model,ck=E.load(seed)
    cases=E.networks(seed*10061+19,networks_n)
    X,Y=E.as_examples(cases)
    p=E.probabilities(model,X)
    real=E.pair_stats(p>=ck['threshold'],Y)
    shuffled=[];rng=np.random.default_rng(seed*10061+23)
    for c in cases:
        fake=c.verified.copy();rng.shuffle(fake)
        f,_=E.pair_features(c.historical,fake)
        shuffled.append(f)
    alt=E.pair_stats(E.probabilities(model,np.concatenate(shuffled))>=ck['threshold'],Y)
    # Mechanism ablation: remove all conditional shared-error measurements and
    # leave raw agreement / individual history accuracy observable.
    ab=X.copy();ab[:,1:4]=0;ab[:,6:8]=0;ab[:,11]=0
    masked=E.pair_stats(E.probabilities(model,ab)>=ck['threshold'],Y)
    return {'seed':seed,'normal':real,'shuffled_verified_history_truth':alt,'remove_conditional_shared_error_features':masked,
            'note':'Post-hoc feature interventions on the learned detector; not new training'}

def run():
    torch.set_num_threads(1)
    out={'ablation':[],'paired_utility':{},'protocol':'Post-hoc tests, new sampled source networks; DEV-only method thresholds; conditional bootstrap.'}
    for seed in E.SEEDS:
        out['ablation'].append(dependence(seed))
    for kind in ('main','weak_copies','confounded','short_history'):
        scores=[matched(s,kind,n=450 if kind=='main' else 350) for s in E.SEEDS]
        out['paired_utility'][kind]={}
        for method in ('residual','agreement','naive','oracle'):
            vals=np.concatenate([p['neural']-p[method] for p in scores])
            out['paired_utility'][kind]['neural_minus_'+method]=conditional_bootstrap(vals,seed=125+len(method)+len(kind))
    (HERE/'results'/'posthoc_controls.json').write_text(json.dumps(out,indent=2))
    for d in out['ablation']:
        print('ablation seed',d['seed'],[(k,v['f1']) for k,v in d.items() if isinstance(v,dict)],flush=True)
    for kind,x in out['paired_utility'].items():
        print('paired',kind,{name:(v['mean'],v['p025'],v['p975']) for name,v in x.items()},flush=True)
    return out
if __name__=='__main__':run()