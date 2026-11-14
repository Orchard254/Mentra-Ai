"""Reproducible inference on E129's sealed synthetic world.
An --audit reveals hidden synthetic edges only AFTER the model predicts.
"""
from __future__ import annotations
import argparse,json
import numpy as np
import torch
import e129_calibration as C
import e129_sealed_world as S
import e128_intervention as E
from e129_evaluate import SEED_EVAL

def predict(seed,mode,episode,method='neural_plus_exact',audit=False):
    assert method in ('old_e128','e129_neural','logistic_control','exact_binomial','neural_plus_exact')
    m,ck=C.load(seed);old,_=E.load(seed)
    rng=np.random.default_rng(SEED_EVAL+seed*5411+S.MODES.index(mode)*13417)
    for _ in range(episode+1):case=S.world(rng,mode)
    pairs,X,N,PS,Z=C.extract(case,old)
    with torch.no_grad():p=torch.sigmoid(m(torch.from_numpy(X))).numpy()
    w=np.asarray(ck['logistic_coef'])[0];q=1/(1+np.exp(-np.clip(X@w+ck['logistic_intercept'][0],-100,100)))
    best=np.argmin(PS,axis=1);pmin=PS[np.arange(len(best)),best];cnt=N[np.arange(len(best)),best]
    proof=pmin<.05/60
    options={'old_e128':1-X[:,18]>=.5,
             'e129_neural':p>=ck['thresholds']['e129_neural']['threshold'],
             'logistic_control':q>=ck['thresholds']['logistic_control']['threshold'],
             'exact_binomial':proof,
             'neural_plus_exact':(p>=ck['thresholds']['e129_neural']['threshold'])&proof&(cnt>=5)}
    decisions=options[method]
    result={'seed':seed,'method':method,'mode':mode,'episode':episode,'decisions':'assert copy or abstain, no negative causal verdict',
            'asserted_copy_links':[[int(a),int(b),int(l),round(float(pval),5)] for (a,b),flag,l,pval in zip(pairs,decisions,best,p) if flag],
            'abstained_possible_edges':int((~decisions).sum()),'visible_probe_count':int((case.probes>=0).sum())}
    if audit:
        result['hidden_true_links_revealed_after_prediction']=[[int(a),int(b),int(case.lags[b])] for a,b in pairs if case.parents[b]==a]
        result['false_accusations']=[[int(a),int(b)] for (a,b),flag in zip(pairs,decisions) if flag and case.parents[b]!=a]
        result['correctly_asserted_links']=[[int(a),int(b)] for (a,b),flag in zip(pairs,decisions) if flag and case.parents[b]==a]
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=C.SEEDS,default=1301)
    p.add_argument('--mode',choices=S.MODES,default='no_copy');p.add_argument('--episode',type=int,default=17)
    p.add_argument('--method',choices=('old_e128','e129_neural','logistic_control','exact_binomial','neural_plus_exact'),default='neural_plus_exact')
    p.add_argument('--audit',action='store_true');args=p.parse_args()
    assert args.episode>=0
    print(json.dumps(predict(args.seed,args.mode,args.episode,args.method,args.audit),indent=2))