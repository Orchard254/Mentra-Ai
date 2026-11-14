"""Frozen E126 vs independent E127 generator; no retraining/tuning on test labels."""
from __future__ import annotations
import sys, json, hashlib
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'mentra_e126'),str(ROOT/'mentra_e125'),str(ROOT/'mentra_e124')]
import e126_unsupervised as E
import e125_hidden_copies as P
import e124_trust as T
from e127_world import networks,SCENARIOS

def cluster_net(net,model,stat=.38):
    feat,pairs=E.sym_features(net.historical,net.verified)
    with torch.no_grad():scores=model(torch.from_numpy(feat)).numpy()
    return P.cluster(len(net.current),pairs,scores>=.5),P.cluster(len(net.current),pairs,feat[:,2]>=stat),list(range(len(net.current)))

def score(seed=1301,n=180):
    torch.set_num_threads(1)
    model,ck=E.load(seed);supervised,_=P.load(seed)
    results={'seed':seed,'frozen_fingerprint':ck['fingerprint'],'conditions':{}}
    for i,mode in enumerate(SCENARIOS):
        cases=networks(seed*327+71+103*i,n,mode)
        names=['E126_zero_shot','Pearson_fixed','independent']
        groups={k:[] for k in names}
        for c in cases:
            g=cluster_net(c,model,.38)
            for k,v in zip(names,g):groups[k].append(v)
        groups['E125_supervised']=[]
        for c in cases:
            f,p=P.pair_features(c.historical,c.verified)
            sup,sk=P.load(seed) if False else (supervised,None)
            # checkpoint threshold from actual stored E125
            _,actual_ck=P.load(seed) if sk is None else (sup,sk)
            groups['E125_supervised'].append(P.cluster(len(c.current),p,P.probabilities(sup,f)>=actual_ck['threshold']))
        results['conditions'][mode]={k:{'complete':E.exact_groups(cases,g),'n':len(cases),'pair_f1':E.pair_f1(cases,g)['f1']} for k,g in groups.items()}
        print(seed,mode,[(k,v['complete']) for k,v in results['conditions'][mode].items()],flush=True)
    return results

if __name__=='__main__':
    results=[score(i) for i in E.SEEDS]
    (HERE/'results'/'zero_shot.json').write_text(json.dumps({'runs':results},indent=2))