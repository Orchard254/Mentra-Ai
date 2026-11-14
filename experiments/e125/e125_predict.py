"""Loaded E125 hidden-copy detector feeding frozen E124 TrustNet; research demo."""
import argparse, hashlib
import numpy as np
import torch
import e125_hidden_copies as E
import e124_trust as T
from pathlib import Path

def example(seed=1301,episode=17,kind='main'):
    torch.set_num_threads(1)
    detector,ck=E.load(seed)
    old,oldck=T.load(seed)
    kwargs={'main':dict(H=48), 'weak_copies':dict(H=48,fidelity=(.75,.88)),
            'confounded':dict(H=48,confound=.25),'short_history':dict(H=16)}[kind]
    net=E.networks(seed*291+episode,1,**kwargs)[0]
    feats,pairs=E.pair_features(net.historical,net.verified)
    probs=E.probabilities(detector,feats)
    inferred=E.cluster(len(net.current),pairs,probs>=ck['threshold'])
    X,M=E.group_features(net,inferred)
    with torch.no_grad():p=float(old(torch.tensor(X[None]),torch.tensor(M[None])).sigmoid()[0])
    # Only diagnostic presentation below accesses true origin groups/current truth.
    return {'seed':seed,'scenario':kind,'history_length':len(net.verified),
        'observed_reporters':[dict(reporter='anonymous-'+str(i),verified_hits=int((net.historical[i]==net.verified).sum()),
                                   current_claim=int(net.current[i])) for i in range(len(net.current))],
        'inferred_groups':inferred,
        'pair_probability':[{'pair':[int(a),int(b)],'p_same_origin':round(float(v),4)} for (a,b),v in zip(pairs,probs)],
        'frozen_E124_p_answer_1':round(p,5),
        'answer_or_abstain':('1' if p>=oldck['threshold'] else '0' if p<=1-oldck['threshold'] else 'ABSTAIN'),
        'diagnostic_only_actual_group_labels':net.roots.tolist(),
        'diagnostic_only_current_correct_answer':net.gold,
        'note':'True labels and origins are displayed only after independent inference. This is a synthetic demonstration.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=E.SEEDS,default=1301)
    p.add_argument('--episode',type=int,default=17);p.add_argument('--kind',choices=['main','weak_copies','confounded','short_history'],default='main')
    a=p.parse_args();import json;print(json.dumps(example(a.seed,a.episode,a.kind),indent=2))