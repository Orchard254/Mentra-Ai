"""Inference using the saved unsupervised E126 checkpoint and frozen E124 trust.
At runtime the E126 predictor sees ONLY historical verified reports and current
report claims, never the hidden group structure or the current target answer.
"""
from __future__ import annotations
import argparse, json
import numpy as np
import torch
import e126_unsupervised as E
import e125_hidden_copies as P
import e124_trust as T

def predict(seed=1301,episode=17,kind='main',audit=False):
    torch.set_num_threads(1)
    configs={'main':dict(n=5,H=48,confound=.06,fidelity=(.90,.985)),
             'short':dict(n=5,H=16,confound=.06,fidelity=(.90,.985)),
             'weak':dict(n=5,H=48,confound=.06,fidelity=(.75,.88)),
             'confounded':dict(n=5,H=48,confound=.25,fidelity=(.90,.985))}
    if kind not in configs:raise ValueError(kind)
    network=P.networks(seed*991+17+episode,1,**configs[kind])[0]
    model,ck=E.load(seed);trust,old_ck=T.load(seed)
    f,pairs=E.sym_features(network.historical,network.verified)
    with torch.no_grad():qs=model(torch.from_numpy(f)).numpy()
    group=P.cluster(len(network.current),pairs,qs>=ck['threshold'])
    features,mask=P.group_features(network,group)
    with torch.no_grad():p=float(trust(torch.from_numpy(features)[None],torch.from_numpy(mask)[None]).sigmoid()[0])
    result={'experiment':'E126','seed':seed,'case_type':kind,'case_id':episode,
            'reported_claims':[int(x) for x in network.current],
            'number_historic_verified_facts':int(network.historical.shape[1]),
            'historical_reporters':[[int(v) for v in line] for line in network.historical],
            'historic_verified_answers':[int(x) for x in network.verified],
            'new_learned_groups':group,
            'inferred_pair_dependencies':[
                {'reporters':[int(a),int(b)],'shared_dependence':round(float(q),4)}
                for (a,b),q in zip(pairs,qs)],
            'frozen_e124_probability_claim_1':round(p,5),
            'frozen_e124_fingerprint':old_ck['fingerprint'],
            'e126_weights_fingerprint':ck['fingerprint']}
    if audit:
        result['audit_only_hidden_true_source_groups']=[int(x) for x in network.roots]
        result['audit_only_current_true_answer']=int(network.gold)
    return result

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=1301,choices=E.SEEDS)
    a.add_argument('--episode',type=int,default=17);a.add_argument('--kind',choices=['main','short','weak','confounded'],default='main')
    a.add_argument('--audit',action='store_true',help='Show withheld synthetic ground truth for AFTER prediction')
    args=a.parse_args();print(json.dumps(predict(args.seed,args.episode,args.kind,args.audit),indent=2))