"""V51 existing development seeds only: symbolic discovery of token relations."""
from __future__ import annotations
import argparse, json, platform, time
from pathlib import Path
import torch
from mentra import native_verifier_feedback_v46 as v46
from mentra.context_binding_v50 import encode_observation,split_orders,layout_orders
from mentra.discovered_binding_v51 import (discover, development_paid_pools,
    UnsupportedGrammar)
from mentra.native_factor_sidecar import task_laws

SEEDS=v46.DEV_SEEDS
BUDGETS=((64,64),(128,32),(128,64),(256,16),(256,32),(256,64),(512,512))
NAMESPACES=('A','B')


def evaluate(parser,mapping,rows,seed):
    features={}
    for part in ('train','test'):
        layout='train' if part=='train' else 'test'
        transformed=[tuple(mapping[t] for t in encode_observation(row.tokens(),seed,layout)) for row in rows[part]]
        features[part]=torch.tensor([parser.infer(t) for t in transformed],dtype=torch.long)
    stages,_,idx=task_laws(features,rows,seed)
    truth=torch.tensor([(r.voice,r.verb%2,r.negative,r.past) for r in rows['test']],dtype=torch.long)
    bits=features['test']
    acc=[max(int((bits[:,j]==truth[:,j]).sum()),int((bits[:,j]!=truth[:,j]).sum())) for j in range(4)]
    return {'factor_correct_up_to_sign':acc,'factor_possible_each':128,
            'new_correct':sum(s['right'] for s in stages[1:]),
            'new_covered':sum(s['coverage'] for s in stages[1:]),
            'new_possible':640,
            'complete_chain':all(s['right']==128 and s['coverage']==128 for s in stages),
            'stages':stages,'downstream_current_task_labels':sum(s['selected_teacher_labels'] for s in stages),
            'old_source_retention':None}


def one(seed, action_count=256, verifier_count=64, namespaces=NAMESPACES):
    if type(seed) is not int or seed not in SEEDS:raise ValueError('PROTECTED_OR_UNKNOWN_SEED')
    if (action_count,verifier_count) not in BUDGETS:raise ValueError('NON_PREDECLARED_DEV_BUDGET')
    if not namespaces or any(x not in NAMESPACES for x in namespaces):raise ValueError('BAD_NAMESPACE')
    rows={p:v46.examples(seed,p) for p in ('train','test')}
    result={}
    for name in namespaces:
        t,f,mapping=development_paid_pools(seed,action_count=action_count,verifier_count=verifier_count,namespace=name)
        start=time.process_time()
        try:
            model=discover(t,f,require_full_budget=(action_count==512 and verifier_count==512))
            stats=evaluate(model,mapping,rows,seed)
            result[name]={'status':'identified','discovery':model.summary(),
                          'test':stats,'discovery_cpu_seconds':time.process_time()-start}
        except (UnsupportedGrammar,ValueError) as exc:
            result[name]={'status':'refused','reason':str(exc),
                          'test':{'new_correct':0,'new_covered':0,'new_possible':640,'complete_chain':False,
                                  'factor_correct_up_to_sign':None},
                          'discovery_cpu_seconds':time.process_time()-start}
    return {'seed':seed,'action_count':action_count,'verifier_queries':verifier_count,
            'arms':result,'teacher_bits_not_used_to_choose_verifier_pairs':True,
            'train_pair_count':len(rows['train']),'test_pair_count':len(rows['test'])}


def study(seeds=SEEDS,action_count=256,verifier_count=64,namespaces=NAMESPACES):
    if (not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s not in SEEDS for s in seeds)):
        raise ValueError('SEALED_OR_UNKNOWN_SEED_REJECTED')
    records=[one(s,action_count,verifier_count,namespaces) for s in seeds]
    summary={}
    for name in namespaces:
        rr=[x['arms'][name] for x in records]
        summary[name]={'identified':sum(x['status']=='identified' for x in rr),
                       'complete_chains':sum(x['test']['complete_chain'] for x in rr),
                       'new_correct':sum(x['test']['new_correct'] for x in rr),
                       'new_covered':sum(x['test']['new_covered'] for x in rr),
                       'new_possible':640*len(rr),
                       'paid_actions':action_count*len(rr),
                       'paid_verifier_bits':verifier_count*len(rr),
                       'trained_neural_parameters':0,
                       'optimizer_steps':0}
    return {'experiment':'V51_DISCOVER_PAIR_GRAMMAR_FROM_ACTIONS_DEV',
            'seeds':list(seeds),'codebooks':list(namespaces),'budgets':{'actions':action_count,'verifier_bits':verifier_count},
            'summary':summary,'records':records,
            'environment':{'python':platform.python_version(),'torch':torch.__version__},
            'train_keys':[list(p) for p in split_orders()['train']],
            'heldout_keys':[list(p) for p in split_orders()['test']],
            'train_pair_layouts':[list(p) for p in layout_orders()['train']],
            'heldout_pair_layouts':[list(p) for p in layout_orders()['test']],
            'limitations':['Symbolic known-class parsing: exactly four disjoint pairs, 12 unique tokens',
                'Assumes four context keys ordered by semantic factor role (position inferred from actions)',
                'Named action IDs supplied, randomly sampled verifier queries return one teacher equality bit each',
                'Per-codebook calibration uses new labels; no zero-shot reuse claim',
                'No neural model trained and no source-weight updates; no continual learning claim',
                'Teacher provides engineered GF2 downstream class with 8 labels per task',
                'Tested repeatedly used development seeds; no sealed runs',
                'Probe budgets explored posthoc; no independent confirmation']}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    p.add_argument('--actions',type=int,choices=[q[0] for q in BUDGETS],default=256)
    p.add_argument('--verifier',type=int,choices=[q[1] for q in BUDGETS],default=64)
    p.add_argument('--codebooks',nargs='+',choices=NAMESPACES,default=list(NAMESPACES))
    p.add_argument('--output',required=True)
    args=p.parse_args()
    out=study(args.seeds,args.actions,args.verifier,args.codebooks)
    f=Path(args.output);f.parent.mkdir(parents=True,exist_ok=True)
    f.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'budgets':out['budgets'],'summary':out['summary']},sort_keys=True))

if __name__=='__main__':main()
