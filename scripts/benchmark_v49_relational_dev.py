"""V49 development-only: test relation order versus bag and native controls."""
from __future__ import annotations
import argparse,copy,json,platform
from pathlib import Path
import torch
from mentra import native_verifier_feedback_v46 as v46
from mentra.native_relational_chain import RoutedMentra,learn,correct,tensors,digest
from mentra.native_factor_sidecar import predicted_factors,task_laws
from mentra.relational_reader_v49 import (
    ConstantBagControl,OrderMomentControl,PairwiseOrderReader,FrozenNativeOrderReader,FrozenNativeBilinearOrderReader,
    encode_observation,encode_teacher_pools,layout_split,fit_graph,DEV_SEEDS)

ARMS=('bag_scratch','order_moment_scratch','pairwise_order_scratch','native_order_random','native_order_pretrained',
      'native_bilinear_random','native_bilinear_pretrained')


def assess(model,rows,seed,layout):
    token_rows={part:torch.tensor([encode_observation(s.tokens(),seed,layout) for s in r],dtype=torch.long)
                for part,r in rows.items()}
    predicted={part:predicted_factors(model,t) for part,t in token_rows.items()}
    truth=torch.tensor([[s.voice,s.verb%2,s.negative,s.past] for s in rows['test']],dtype=torch.long)
    estimate=predicted['test']
    recover=[max(int((estimate[:,j]==truth[:,j]).sum()),int((estimate[:,j]!=truth[:,j]).sum())) for j in range(4)]
    stages, _, _=task_laws(predicted,rows,seed)
    return {'factor_correct_up_to_sign':recover,'factor_possible_each':len(rows['test']),
            'new_correct':sum(s['right'] for s in stages[1:]),
            'new_covered':sum(s['coverage'] for s in stages[1:]),
            'new_possible':640,
            'complete_chain':all(s['coverage']==128 and s['right']==128 for s in stages),
            'stage_correct':[s['right'] for s in stages],
            'stage_covered':[s['coverage'] for s in stages]}


def one(seed,*,steps=100,arms=ARMS):
    if type(seed) is not int or seed not in DEV_SEEDS:raise ValueError('ONLY_HISTORICAL_DEV_SEEDS')
    if any(arm not in ARMS for arm in arms) or not arms:raise ValueError('UNREGISTERED_ARM')
    torch.set_num_threads(2)
    rows={p:v46.examples(seed,p) for p in ('train','val','test')}
    data={p:tensors(rows[p],0) for p in rows}
    initial=RoutedMentra(seed);initial.add_route(seed,0)
    source=copy.deepcopy(initial)
    learn(source,0,data['train'],data['val'],seed,0,200,True)
    digest_before=digest(source.native.parameters())
    source_right=correct(source,data['test'],0)
    actions=v46.action_triplets(seed,rows['train'])
    verifier=v46.verifier_pairs(seed,rows['train'])
    v46.validate_feedback(verifier,rows['train'])
    t,f=encode_teacher_pools(actions,verifier,seed)
    calibration=[x for q in t for x in q[:2]]+[x for q in f for x in q[:2]]
    result={}
    for arm in arms:
        if arm=='bag_scratch':model=ConstantBagControl(seed)
        elif arm=='order_moment_scratch':model=OrderMomentControl(seed)
        elif arm=='pairwise_order_scratch':model=PairwiseOrderReader(seed)
        else:
            native=copy.deepcopy(source if arm.endswith('pretrained') else initial)
            model=(FrozenNativeBilinearOrderReader(native,seed,calibration)
                   if arm.startswith('native_bilinear_') else FrozenNativeOrderReader(native,seed,calibration))
        cost=fit_graph(model,t,f,seed,steps=steps)
        score={layout:assess(model,rows,seed,layout) for layout in ('train','test')}
        result[arm]={'training':cost,'score':score,'source_steps_charged':200 if arm.endswith('pretrained') else 0}
    if digest(source.native.parameters())!=digest_before or correct(source,data['test'],0)!=source_right:
        raise AssertionError('SOURCE_WEIGHTS_OR_SCORE_CHANGED')
    return {'seed':seed,'original_source_correct':source_right,'arms':result,
            'source_digest_unchanged':True,'actions':len(t),'verifier_bits':len(f)}


def study(seeds,*,steps=100,arms=ARMS):
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS for s in seeds):
        raise ValueError('ONLY_UNIQUE_HISTORICAL_DEV_SEEDS')
    records=[one(s,steps=steps,arms=arms) for s in seeds]
    summary={arm:{layout:{
        'new_correct':sum(r['arms'][arm]['score'][layout]['new_correct'] for r in records),
        'new_covered':sum(r['arms'][arm]['score'][layout]['new_covered'] for r in records),
        'new_possible':640*len(records),
        'complete_chains':sum(r['arms'][arm]['score'][layout]['complete_chain'] for r in records),
        'factor_correct_up_to_sign':[sum(r['arms'][arm]['score'][layout]['factor_correct_up_to_sign'][j] for r in records) for j in range(4)]
    } for layout in ('train','test')} for arm in arms}
    return {'experiment':'V49_ANTISYMMETRIC_RELATIONAL_CONTENT_DEVELOPMENT',
            'source':'hash-verified original V46 dependencies, local runtime only',
            'python':platform.python_version(),'torch':torch.__version__,
            'seeds':list(seeds),'factor_optimizer_steps':steps,'layouts':{
                k:[list(x) for x in v] for k,v in layout_split().items()},
            'teacher_sampled_action_records':512,'teacher_sampled_verifier_comparisons':512,
            'protected_seeds_not_evaluated':[64801,64802,64803,64804,64805],
            'summary':summary,'records':records,
            'limitations':['Data generator supplies four named binary factors and action IDs',
                           'Artificial pair-token codebook is fixed; no natural language generalization',
                           'Pretrained source is frozen, no shared-weight continual learning',
                           'Graph pseudo-labels are derived from physical action and verifier comparisons',
                           'No hidden factor state bits supplied to factor optimization',
                           'Heldout layout permutations are novel; vocabulary and factor mechanisms are not',
                           'Downstream rule family uses fixed researcher-engineered affine GF(2) solver']}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=list(DEV_SEEDS))
    p.add_argument('--steps',type=int,choices=(20,50,100,200),default=100)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--output',required=True)
    a=p.parse_args()
    result=study(a.seeds,steps=a.steps,arms=a.arms)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'steps':a.steps,'summary':result['summary']},sort_keys=True),flush=True)
if __name__=='__main__':main()
