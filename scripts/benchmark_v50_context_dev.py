"""V50 development-only contextual binding; no protected-seed option."""
from __future__ import annotations
import argparse,copy,json,platform
from pathlib import Path
import torch
from mentra import native_verifier_feedback_v46 as v46
from mentra.native_relational_chain import RoutedMentra, learn, correct, tensors, digest
from mentra.native_factor_sidecar import predicted_factors,task_laws
from mentra.context_binding_v50 import (DEV_SEEDS,encode_observation,teacher_pools,
    BagControl,StaticPairControl,KeyBindingReader,NoKeyMatchedReader,NativeKeyBindingReader,fit,split_orders,layout_orders)
ARMS=('bag_control','static_pair_control','no_key_matched','context_key_binding','native_key_random','native_key_pretrained')

def evaluate(model,rows,seed,part='test'):
    tokens={p:torch.tensor([encode_observation(s.tokens(),seed,'train' if p=='train' else part) for s in data],dtype=torch.long)
            for p,data in rows.items()}
    prediction={p:predicted_factors(model,x) for p,x in tokens.items()}
    stages,_,_=task_laws(prediction,rows,seed)
    truth=torch.tensor([[s.voice,s.verb%2,s.negative,s.past] for s in rows['test']],dtype=torch.long)
    bits=prediction['test'];rec=[max(int((bits[:,j]==truth[:,j]).sum()),int((bits[:,j]!=truth[:,j]).sum())) for j in range(4)]
    return {'new_correct':sum(s['right'] for s in stages[1:]),'new_covered':sum(s['coverage'] for s in stages[1:]),
            'new_possible':640,'full_chain':all(s['right']==128 and s['coverage']==128 for s in stages),
            'factor_up_to_sign':rec,'stages':stages}

def one(seed,steps=100,arms=ARMS):
    if type(seed) is not int or seed not in DEV_SEEDS:raise ValueError('UNREGISTERED_DEVELOPMENT_SEED')
    if not arms or any(a not in ARMS for a in arms):raise ValueError('INVALID_ARMS')
    torch.set_num_threads(2)
    rows={p:v46.examples(seed,p) for p in ('train','val','test')}
    tensors_data={p:tensors(rows[p],0) for p in rows}
    initial=RoutedMentra(seed);initial.add_route(seed,0)
    source=copy.deepcopy(initial)
    learn(source,0,tensors_data['train'],tensors_data['val'],seed,0,200,True)
    source_hash=digest(source.native.parameters()); source_score=correct(source,tensors_data['test'],0)
    actions=v46.action_triplets(seed,rows['train']);verifier=v46.verifier_pairs(seed,rows['train'])
    v46.validate_feedback(verifier,rows['train'])
    t,f=teacher_pools(actions,verifier,seed)
    calibration=[z for rec in t for z in rec[:2]]+[z for rec in f for z in rec[:2]]
    records={}
    for arm in arms:
        if arm=='bag_control':model=BagControl(seed)
        elif arm=='static_pair_control':model=StaticPairControl(seed)
        elif arm=='context_key_binding':model=KeyBindingReader(seed)
        elif arm=='no_key_matched':model=NoKeyMatchedReader(seed)
        else:model=NativeKeyBindingReader(copy.deepcopy(source if arm.endswith('pretrained') else initial),seed,calibration)
        cost=fit(model,t,f,seed,steps)
        score=evaluate(model,rows,seed)
        records[arm]={'training':cost,'test':score,'source_steps_charged':200 if arm.endswith('pretrained') else 0}
    if digest(source.native.parameters())!=source_hash or correct(source,tensors_data['test'],0)!=source_score:
        raise AssertionError('SOURCE_MUTATED')
    return {'seed':seed,'source_test_correct':source_score,'actions':len(t),'verifier_comparisons':len(f),'arms':records}

def study(seeds,steps=100,arms=ARMS):
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s not in DEV_SEEDS for s in seeds):
        raise ValueError('ONLY_EXISTING_DEV_SEEDS')
    rec=[one(s,steps,arms) for s in seeds]
    summary={a:{'new_correct':sum(r['arms'][a]['test']['new_correct'] for r in rec),
                'new_covered':sum(r['arms'][a]['test']['new_covered'] for r in rec),
                'new_possible':640*len(rec),'chains':sum(r['arms'][a]['test']['full_chain'] for r in rec),
                'factor_up_to_sign':[sum(r['arms'][a]['test']['factor_up_to_sign'][j] for r in rec) for j in range(4)],
                'trainable_params':rec[0]['arms'][a]['training']['trainable_params']} for a in arms}
    return {'experiment':'V50_CONTEXT_CONDITIONED_PAIR_BINDING_DEV','seeds':list(seeds),'steps':steps,
            'summary':summary,'records':rec,'python':platform.python_version(),'torch':torch.__version__,
            'train_key_permutations':[list(x) for x in split_orders()['train']],
            'test_key_permutations':[list(x) for x in split_orders()['test']],
            'train_layout_permutations':[list(x) for x in layout_orders()['train']],
            'test_layout_permutations':[list(x) for x in layout_orders()['test']],
            'limits':['The teacher supplies action IDs and current task labels','Engineered token pairs and permutation key grammar',
                      'No factor-state labels supplied to reader optimizer','Source native weights frozen, not real continual plasticity',
                      'No protected evaluation seeds','Eight-token bag shortcut removed; no natural-language understanding']}

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=list(DEV_SEEDS))
    p.add_argument('--steps',type=int,choices=[20,50,100,200],default=100)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--output',required=True);a=p.parse_args()
    r=study(a.seeds,a.steps,a.arms)
    f=Path(a.output);f.parent.mkdir(parents=True,exist_ok=True);f.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'steps':a.steps,'summary':r['summary']},sort_keys=True),flush=True)
if __name__=='__main__':main()
