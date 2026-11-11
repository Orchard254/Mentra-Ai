"""V48 matched content-dependent vs fixed-position factor readers.

Only previously used dev seeds 64701..64703. Fixed V46 action/verifier pools.
Preserve old source; task labels read only in scoring. No sealed runs.
"""
from __future__ import annotations
import argparse
import copy
import json
import platform
from pathlib import Path
import torch
from mentra import native_verifier_feedback_v46 as v46
from mentra.native_relational_chain import RoutedMentra, tensors, learn, correct, digest
from mentra.native_factor_recovery_v47 import DEV_SEEDS
from mentra.content_reader_v48 import ContentBagReader, NativeContentAttentionReader, train_content
from mentra.native_factor_sidecar import task_laws, predicted_factors
from scripts.benchmark_v47_position_transfer_dev import transported, transport_pools

LAYOUTS = ('original','reversed','alternating')
ARMS = ('content_bag_scratch','native_content_pretrained','native_content_scratch')
CHECKPOINTS=(5,10,20,50,100)


def score(model, rows, layout):
    observations={part:predicted_factors(model,torch.tensor([transported(s.tokens(),layout) for s in r],dtype=torch.long))
                  for part,r in rows.items()}
    truth=torch.tensor([[s.voice,s.verb%2,s.negative,s.past] for s in rows['test']],dtype=torch.long)
    p=observations['test']
    diag=[max(int((p[:,j]==truth[:,j]).sum()),int((p[:,j]!=truth[:,j]).sum())) for j in range(4)]
    stages, _, _=task_laws(observations,rows,0)
    return {'up_to_sign_factor_correct':diag, 'all_four_full':all(v==128 for v in diag),
            'new_correct':sum(s['right'] for s in stages[1:]),
            'new_covered':sum(s['coverage'] for s in stages[1:]),
            'new_possible':640,
            'complete_chain':all(s['right']==128 and s['coverage']==128 for s in stages),
            'stage_right':[s['right'] for s in stages],
            'stage_coverage':[s['coverage'] for s in stages]}


def run(seed,*,layouts=LAYOUTS,steps=50,checkpoints=False):
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValueError('DEVELOPMENT_SEEDS_ONLY')
    if not layouts or any(x not in LAYOUTS for x in layouts):
        raise ValueError('UNREGISTERED_LAYOUT')
    torch.set_num_threads(2)
    rows={part:v46.examples(seed,part) for part in ('train','val','test')}
    old={part:tensors(rows[part],0) for part in rows}
    initial=RoutedMentra(seed);initial.add_route(seed,0)
    source=copy.deepcopy(initial)
    learn(source,0,old['train'],old['val'],seed,0,200,True)
    digest_before=digest(source.native.parameters())
    source_right=correct(source,old['test'],0)
    actions=v46.action_triplets(seed,rows['train']);verifier=v46.verifier_pairs(seed,rows['train'])
    v46.validate_feedback(verifier,rows['train'])
    results={}
    for layout in layouts:
        transitions,feedback=transport_pools(actions,verifier,layout)
        results[layout]={}
        for arm in ARMS:
            base=copy.deepcopy(source if arm=='native_content_pretrained' else initial)
            model=(ContentBagReader(seed,transitions,feedback) if arm=='content_bag_scratch' else
                   NativeContentAttentionReader(base,seed,transitions,feedback))
            if checkpoints:
                # Fit each budget independently from an identical initialization.
                # Graph minibatches follow the same deterministic sequence prefix;
                # no weights or optimizer state carry over between curve points.
                curves={}
                for k in CHECKPOINTS:
                    init=copy.deepcopy(source if arm=='native_content_pretrained' else initial)
                    ck=(ContentBagReader(seed,transitions,feedback) if arm=='content_bag_scratch' else
                        NativeContentAttentionReader(init,seed,transitions,feedback))
                    cost=train_content(ck,transitions,feedback,seed,steps=k)
                    curves[str(k)]={'cost':cost,'score':score(ck,rows,layout)}
                outcome={'curves':curves,'score':curves[str(steps)]['score'],
                         'training':curves[str(steps)]['cost']}
            else:
                cost=train_content(model,transitions,feedback,seed,steps=steps)
                outcome={'score':score(model,rows,layout),'training':cost}
            outcome['source_steps_charged']=200 if arm=='native_content_pretrained' else 0
            results[layout][arm]=outcome
    if digest(source.native.parameters())!=digest_before or correct(source,old['test'],0)!=source_right:
        raise AssertionError('SOURCE_CHANGED')
    return {'seed':seed,'source_old_correct':source_right,'source_unchanged':True,'layouts':results,
            'fixed_action_records':len(actions),'fixed_verifier_bits':len(verifier)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=list(DEV_SEEDS))
    p.add_argument('--layouts',nargs='+',choices=LAYOUTS,default=list(LAYOUTS))
    p.add_argument('--steps',type=int,choices=(5,10,20,50,100,200),default=50)
    p.add_argument('--checkpoints',action='store_true');p.add_argument('--output',required=True)
    a=p.parse_args()
    if not a.seeds or len(a.seeds)!=len(set(a.seeds)) or any(s not in DEV_SEEDS for s in a.seeds):
        raise ValueError('ONLY_EXISTING_DEV_SEEDS')
    rows=[run(s,layouts=a.layouts,steps=a.steps,checkpoints=a.checkpoints) for s in a.seeds]
    doc={'experiment':'V48_CONTENT_DEPENDENT_FACTOR_READER_DEVELOPMENT','seeds':a.seeds,'layouts':a.layouts,
         'factor_steps':a.steps,'unopened_sealed_seeds':list(range(64801,64806)),
         'python':platform.python_version(),'torch':torch.__version__,'records':rows,
         'limits':['Synthetic fixed vocabulary/action names and engineered affine law family',
                   'All reader learning uses ONLY action and verifier graph labels',
                   'Factor truth and task labels appear ONLY in read-only scoring',
                   'Pretrained source is frozen; no shared continual-learning claim',
                   'Same seen development seeds, not heldout confirmation']}
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(doc,indent=2,sort_keys=True)+'\n')
    for row in rows:
        print(json.dumps({'seed':row['seed'],'outcomes':{lay:{arm:dict(new_correct=o['score']['new_correct'],new_covered=o['score']['new_covered'],factors=o['score']['up_to_sign_factor_correct']) for arm,o in arms.items()} for lay,arms in row['layouts'].items()}},sort_keys=True),flush=True)
if __name__=='__main__':main()
