"""Read-only out-of-template diagnostic after graph-only mixed-layout training.

The heldout template is never in the action, verifier, or calibration pools.
No factor or rule labels from that template enter optimization or choice.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import torch
from mentra import native_verifier_feedback_v46 as v46
from mentra.native_relational_chain import RoutedMentra, tensors, learn, correct, digest
from mentra.content_reader_v48 import ContentBagReader, NativeContentAttentionReader, train_content
from mentra.native_factor_sidecar import task_laws, predicted_factors
from mentra.native_factor_recovery_v47 import DEV_SEEDS
from scripts.benchmark_v47_position_transfer_dev import transported, transport_pools

UNSEEN_ORDER=(3,4,5,6,1,2)

def unseen_template(tokens):
    row=tuple(int(v) for v in tokens)
    if len(row)!=8:raise ValueError('BAD_ROW')
    return (row[0],*(row[p] for p in UNSEEN_ORDER),row[7])


def run(seed,steps=100):
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValueError('ONLY_EXISTING_DEV_SEEDS')
    torch.set_num_threads(2)
    rows={p:v46.examples(seed,p) for p in ('train','val','test')}
    initial=RoutedMentra(seed);initial.add_route(seed,0)
    source=copy.deepcopy(initial)
    old={p:tensors(rows[p],0) for p in rows}
    learn(source,0,old['train'],old['val'],seed,0,200,True)
    old_score=correct(source,old['test'],0)
    old_sha=digest(source.native.parameters())
    transitions,feedback=transport_pools(v46.action_triplets(seed,rows['train']),v46.verifier_pairs(seed,rows['train']),'alternating')
    out={}
    for arm in ('bag','native_pretrained','native_scratch'):
        base=copy.deepcopy(source if arm=='native_pretrained' else initial)
        model=(ContentBagReader(seed,transitions,feedback) if arm=='bag' else
               NativeContentAttentionReader(base,seed,transitions,feedback))
        costs=train_content(model,transitions,feedback,seed,steps=steps)
        train_pred=predicted_factors(model,torch.tensor([transported(s.tokens(),'alternating') for s in rows['train']],dtype=torch.long))
        val_pred=predicted_factors(model,torch.tensor([transported(s.tokens(),'alternating') for s in rows['val']],dtype=torch.long))
        test_pred=predicted_factors(model,torch.tensor([unseen_template(s.tokens()) for s in rows['test']],dtype=torch.long))
        state_truth=torch.tensor([[s.voice,s.verb%2,s.negative,s.past] for s in rows['test']],dtype=torch.long)
        factors=[max(int((test_pred[:,j]==state_truth[:,j]).sum()),int((test_pred[:,j]!=state_truth[:,j]).sum())) for j in range(4)]
        stages,_,_=task_laws({'train':train_pred,'val':val_pred,'test':test_pred},rows,seed)
        out[arm]={'up_to_sign_factor_correct':factors,
                  'new_correct':sum(x['right'] for x in stages[1:]),
                  'new_covered':sum(x['coverage'] for x in stages[1:]),
                  'new_possible':640,
                  'full_chain':all(x['right']==128 and x['coverage']==128 for x in stages),
                  'stage_right':[x['right'] for x in stages],
                  'cost':costs,'source_steps_charged':200 if arm=='native_pretrained' else 0}
    if digest(source.native.parameters())!=old_sha or correct(source,old['test'],0)!=old_score:
        raise AssertionError('SOURCE_WEIGHTS_OR_SCORE_CHANGED')
    return {'seed':seed,'old_source_correct':old_score,'training_layout':'alternating',
            'unseen_test_order':UNSEEN_ORDER,'results':out}


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=list(DEV_SEEDS))
    p.add_argument('--steps',type=int,choices=(5,10,20,50,100,200),default=100)
    p.add_argument('--output',required=True);a=p.parse_args()
    if not a.seeds or any(s not in DEV_SEEDS for s in a.seeds) or len(set(a.seeds))!=len(a.seeds):
        raise ValueError('ONLY_EXISTING_DEV_SEEDS')
    data={'study':'V48_UNSEEN_TEMPLATE_DEVELOPMENT','records':[run(s,a.steps) for s in a.seeds],
          'limits':['An OOD template but NOT an OOD vocabulary or grammar',
                    'Readout trained on alternating layout and evaluated on unseen rotation',
                    'V46 action IDs and verifier labels supplied; true heldout bits scoring-only',
                    'Already observed dev seeds, no sealed evaluation']}
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    for r in data['records']:
        print(json.dumps({'seed':r['seed'],'outcomes':{a:{k:v for k,v in s.items() if k in ('up_to_sign_factor_correct','new_correct','new_covered')} for a,s in r['results'].items()}},sort_keys=True),flush=True)
if __name__=='__main__':main()
