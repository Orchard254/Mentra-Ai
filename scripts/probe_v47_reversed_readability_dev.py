"""Read-only supervised *diagnostic* probe on V47's reversed template.

Ground-truth factor bits from development TRAIN are consumed ONLY by a ridge
probe; they never update the native model or V47's graph-trained reader.
This is NOT an operational V47 learner, and cannot be used for adaptation or
model choice on unseen/sealed examples.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
from pathlib import Path

import torch

from mentra import native_verifier_feedback_v46 as v46
from mentra.native_relational_chain import RoutedMentra, tensors, learn, digest, correct
from scripts.benchmark_v47_position_transfer_dev import (
    transported, transport_pools, cardinality_position_policy,
)
from scripts.diagnose_v46_source_checkpoint_readability import ridge_predict

DEV_SEEDS=(64701,64702,64703)


def hidden(model,x):
    native=model.native
    native.eval()
    with torch.no_grad():
        tokens=x.clone();tokens[:,-1]=0
        return native.final_norm(native.blocks(
            native.token_embedding(tokens)+
            native.position_embedding(torch.arange(8,device=x.device))[None]))


def probe_seed(seed):
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValueError('ONLY_HISTORICAL_DEVELOPMENT_SEEDS')
    torch.set_num_threads(2)
    rows={p:v46.examples(seed,p) for p in ('train','val','test')}
    tasks={p:tensors(rows[p],0) for p in rows}
    scratch=RoutedMentra(seed);scratch.add_route(seed,0)
    pretrained=copy.deepcopy(scratch)
    learn(pretrained,0,tasks['train'],tasks['val'],seed,0,200,True)
    frozen_before={n:digest(m.native.parameters()) for n,m in
                   [('scratch',scratch),('pretrained',pretrained)]}
    triples=v46.action_triplets(seed,rows['train'])
    feedback=v46.verifier_pairs(seed,rows['train'])
    shifted,_=transport_pools(triples,feedback,'reversed')
    positions=cardinality_position_policy(shifted)
    token={p:torch.tensor([transported(s.tokens(),'reversed') for s in rows[p]],
                          dtype=torch.long) for p in ('train','test')}
    bit={p:torch.tensor([[s.voice,s.verb%2,s.negative,s.past] for s in rows[p]],
                        dtype=torch.float64) for p in ('train','test')}
    arms={}
    for name,model in [('scratch',scratch),('pretrained',pretrained)]:
        tr=hidden(model,token['train'])
        te=hidden(model,token['test'])
        scores=[]
        for j,pos in enumerate(positions):
            prediction=ridge_predict(tr[:,pos,:],bit['train'][:,j],te[:,pos,:])
            scores.append(int(((prediction>0).long()==bit['test'][:,j].long()).sum()))
        arms[name]={'factor_correct':scores,'factor_possible_each':len(rows['test']),
                    'source_test_correct':correct(model,tasks['test'],0)}
    for name,model in [('scratch',scratch),('pretrained',pretrained)]:
        if digest(model.native.parameters())!=frozen_before[name]:
            raise AssertionError('PROBE_CHANGED_SOURCE_WEIGHTS')
    return {'seed':seed,'positions':list(positions),'arms':arms,
            'true_factor_bits_for_ridge_training_only':256*4,
            'true_factor_bits_entered_operational_gradients':0,
            'native_source_weights_changed_by_probe':False}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',nargs='+',type=int,required=True)
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    if not args.seeds or len(set(args.seeds))!=len(args.seeds) or any(s not in DEV_SEEDS for s in args.seeds):
        raise ValueError('DEV_ONLY_NO_PROTECTED_SEEDS')
    records=[probe_seed(seed) for seed in args.seeds]
    data={'study':'V47_REVERSED_LAYOUT_DIAGNOSTIC_LINEAR_READABILITY',
          'seeds':args.seeds,'records':records,
          'runtime':{'python':platform.python_version(),'torch':torch.__version__},
          'interpretation':'TRUE factor bits used by read-only ridge probes ONLY, not V47 training',
          'no_sealed_seed_execution':True}
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'seeds':args.seeds,'probes':[x['arms'] for x in records]},sort_keys=True))

if __name__=='__main__':
    main()
