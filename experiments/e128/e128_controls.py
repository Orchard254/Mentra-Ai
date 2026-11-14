"""Post-hoc E128 controls. Statistical choices locked before fresh confirmation.
A stronger parametric binomial Bayes factor is added AFTER first E128 results.
No copying/source-group labels are used to fit or tune this statistic.
"""
from __future__ import annotations
import json,math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from e128_intervention import (HERE,SEEDS,MODES,World,load,world,ordered_pairs,
                                predicted,classical_randomization,direction_metric)

def bayes_direction(c,stop=120,match_if_copied=.78,prior_any_copy=.10):
    """Strong no-neural assumed-effect LRT; fixed priors/likelihoods.
    Gold graph is never read. Posterior for [none,lag0,lag1,lag2].
    Prior 0.10 total directed edge; alternatives fixed 0.78 match probability.
    Formula is Bernoulli Bayes factor vs random-bit match under null (0.5).
    Not called preregistered: this comparator was built after initial neural results.
    """
    ps=ordered_pairs(len(c.reports));pred=[];bestlag=[];prob=[]
    for a,b in ps:
        logs=[math.log(1-prior_any_copy)]
        for lag in (0,1,2):
            t=np.arange(0,stop-lag)
            valid=(c.probes[t]==a)&(c.probes[t+lag]!=b)
            tt=t[valid]
            hits=int((c.canaries[tt]==c.reports[b,tt+lag]).sum());n=len(tt)
            logbf=(hits*math.log(match_if_copied/.5)+(n-hits)*math.log((1-match_if_copied)/.5))
            logs.append(math.log(prior_any_copy/3)+logbf)
        v=np.exp(np.array(logs)-logsumexp(logs))
        pred.append(1-v[0]>=.5);bestlag.append(int(np.argmax(v[1:])));prob.append(float(1-v[0]))
    return ps,np.asarray(pred),np.asarray(bestlag),np.asarray(prob)

def pooled_stats(items):
    out={}
    for rec in items:
        for model,d in rec.items():
            s=out.setdefault(model,{k:0 for k in d});
            for k,v in d.items():s[k]=s.get(k,0)+int(v)
    return out

def permutation_control(model,c,seed):
    # Counterfactual observational audit, not a physical graph intervention:
    # scramble ONLY known canary bit identities, preserving reporting histories.
    # The model must lose positive causal evidence when probe/randomized bit
    # association is scrambled. Gold remains sealed.
    rng=np.random.default_rng(seed)
    ghost=World(c.reports,c.verified,c.probes,rng.permutation(c.canaries),
                c.parents,c.lags,c.leaks,c.mode)
    pair,predq,real,_=predicted(model,c)
    _,q,changed,_=predicted(model,ghost)
    gold=np.array([c.parents[b]==a for a,b in pair])
    return dict(true_edges=int(gold.sum()),correct_true_edges_before=int((gold&real).sum()),
                correct_true_edges_after_canary_shuffle=int((gold&changed).sum()),
                predicted_edges_before=int(real.sum()),predicted_edges_after=int(changed.sum()),
                average_link_confidence_before=float((1-predq[:,0]).mean()),
                average_link_confidence_after=float((1-q[:,0]).mean()))

def evaluate_controls(seed,n=100,mode=None,starting=92000):
    model,_=load(seed)
    modes=MODES if mode is None else (mode,)
    res={'seed':seed,'posthoc_parametric_bayes':{'match_prob':.78,'prior_any_edge':.10},'conditions':{}}
    for j,mod in enumerate(modes):
        rng=np.random.default_rng(seed*801+starting+j*193)
        records=[];perm=[];examples=[]
        for k in range(n):
            c=world(rng,mod)
            pairs,q,nn,lg=predicted(model,c)
            bp,stat,statlag,pvals=classical_randomization(c)
            cp,bay,blag,post=bayes_direction(c)
            assert pairs==bp==cp
            records.append({'E128_learned':direction_metric(c,pairs,nn,lg),
                            'randomized_binomial':direction_metric(c,bp,stat,statlag),
                            'posthoc_parametric_bayes':direction_metric(c,cp,bay,blag)})
            if k<min(n,35):perm.append(permutation_control(model,c,seed*17+k+j*911))
            if not direction_metric(c,pairs,nn)['exact_directed_network'] and len(examples)<3:
                examples.append({'example':k,'gold_edges':[[int(a),int(b),int(c.lags[b])] for a,b in pairs if c.parents[b]==a],
                                 'E128_edges':[[int(a),int(b),int(z)] for (a,b),yes,z in zip(pairs,nn,lg) if yes],
                                 'bayes_edges':[[int(a),int(b),int(z)] for (a,b),yes,z in zip(cp,bay,blag) if yes]})
        sums=pooled_stats(records)
        pc={'n':len(perm),'true_edges':sum(x['true_edges'] for x in perm),
            'recovered_true_edges_before':sum(x['correct_true_edges_before'] for x in perm),
            'recovered_true_edges_after_shuffled':sum(x['correct_true_edges_after_canary_shuffle'] for x in perm),
            'mean_link_confidence_before':float(np.mean([x['average_link_confidence_before'] for x in perm])),
            'mean_link_confidence_after':float(np.mean([x['average_link_confidence_after'] for x in perm]))}
        res['conditions'][mod]={'networks':n,'metrics':sums,'canary_permutation':pc,'error_examples':examples}
        print('control',seed,mod,{k:v['exact_directed_network'] for k,v in sums.items()},flush=True)
    return res

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=1301);p.add_argument('--n',type=int,default=100)
    a=p.parse_args()
    out=evaluate_controls(a.seed,a.n)
    (HERE/'results'/f'controls_{a.seed}.json').write_text(json.dumps(out,indent=2))