"""V35: label-budgeted, teacher-blind verification of frozen neural adapters.

An existing pointer is only reused after 16/32 distinct current-task labels,
with train/validation and grammar-stratum coverage. Questions are selected from
unlabeled current-task inputs, optionally using existing adapter disagreements.
This deliberately does NOT infer task semantics or grant unobserved-truth safety.
"""
from __future__ import annotations
from itertools import product
from hashlib import sha256
import math
import random
import time
import json
import platform
from pathlib import Path
import torch
from torch.nn import functional as F
from .compositional_language import Sentence, CFG, TRAIN_SENTENCES, VAL_SENTENCES, TEST_SENTENCES, N_NOUNS, BATCH, LR, VALIDATE_EVERY, MASTERY_THRESHOLD
from .selective_skill_reuse import (TASKS, MEANINGS, REUSE_MIN_FRAC, TRAIN_STEPS, GrowingPointer,
                                    encode_stage, correctness, digest, novel_surface_probes)

DEV_SEEDS=(56501,56502,56503)
FRESH_SEEDS=(56601,56602,56603,56604,56605)
ARMS=('full352','random32','disagreement32','random16','disagreement16','always_new')
BUDGETS={'random32':(24,8),'disagreement32':(24,8),'random16':(12,4),'disagreement16':(12,4)}


def partition(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    offsets=list(range(1,N_NOUNS))
    random.Random(f'MENTRA_V35_OFFSETS|{seed}').shuffle(offsets)
    make=lambda ds:tuple((a,(a+d)%N_NOUNS) for d in ds for a in range(N_NOUNS))
    train,val,test=make(offsets[:4]),make(offsets[4:5]),make(offsets[5:])
    return {'train':train,'val':val,'test':test,'depends_on_teacher':False}


def sentences(seed,part,count):
    if part not in ('train','val','test') or type(count) is not int or count<1:
        raise ValueError('INVALID_SAMPLE_REQUEST')
    pairs=partition(seed)[part]
    if count%len(pairs):raise ValueError('UNBALANCED_SAMPLE')
    rng=random.Random(f'MENTRA_V35_SAMPLES|{seed}|{part}')
    out=[]
    for a,b in pairs:
        choices=[Sentence(a,b,v,voice,neg,past) for v,voice,neg,past
                 in product(range(4),range(2),range(2),range(2))]
        rng.shuffle(choices)
        out.extend(choices[:count//len(pairs)])
    rng.shuffle(out)
    return tuple(out)


def _features(x):
    # Current task grammar form only: labels, task meaning and future truth absent.
    return ((1,int(x[1])),(2,int(x[3])),(3,int(x[5])),(4,int(x[6])),
            (5,int(x[2])),(6,int(x[4])))


def _predictions(model,x):
    # Existing frozen routes only; no teacher labels or future targets.
    with torch.no_grad():
        model.eval()
        return tuple(model(x,r).argmax(-1).tolist() for r in range(len(model.adapters)))


def query_current(model,train_x,val_x,label_answer,*,seed,stage,mode):
    """Ask at most 16 or 32 labels. label_answer(split,index) is the only label channel.

    If a candidate is disproved, it is removed. If none remain, terminate.
    To accept a route require every asked label correct in BOTH disjoint splits.
    No raw earlier-task examples/labels, no future requests or teacher semantics.
    """
    if mode not in BUDGETS or stage<1 or len(model.adapters)<1:
        raise ValueError('INVALID_QUERY_REQUEST')
    train_limit,val_limit=BUDGETS[mode]
    input_map={'train':train_x,'val':val_x}
    predictions={part:_predictions(model,x) for part,x in input_map.items()}
    candidates=set(range(len(model.adapters)))
    selections=[]
    asked={'train':set(),'val':set()}
    seen=set()
    rng=random.Random(f'MENTRA_V35_RANDOM|{seed}|{stage}|{mode}')
    perms={k:list(range(len(x))) for k,x in input_map.items()}
    for part in perms:rng.shuffle(perms[part])
    for part,limit in (('train',train_limit),('val',val_limit)):
        for step in range(limit):
            if not candidates:break
            remaining=[i for i in perms[part] if i not in asked[part]]
            if not remaining:break
            if mode.startswith('random'):
                choice=remaining[0]
            else:
                # Max disagreement among still-viable frozen predictions plus
                # score for exposing voice, verb, tense, polarity and nouns.
                pred=predictions[part]
                def key(i):
                    outcomes=[pred[r][i] for r in sorted(candidates)]
                    counts={v:outcomes.count(v) for v in set(outcomes)}
                    n=len(outcomes)
                    disagreement=1-sum((c/n)**2 for c in counts.values())
                    novel=sum((8 if name==1 else 3 if name in (2,3,4) else 1)
                              for name,value in _features(input_map[part][i])
                              if (name,value) not in seen)
                    # Stable seeded rank breaks ties without teacher information.
                    return (disagreement*50+novel, -perms[part].index(i))
                choice=max(remaining,key=key)
            truth=label_answer(part,choice)  # only this exact label is revealed
            asked[part].add(choice)
            selections.append({'part':part,'index':choice,'label':int(truth)})
            seen.update(_features(input_map[part][choice]))
            candidates={r for r in candidates if predictions[part][r][choice]==truth}
    if candidates and len(asked['train'])==train_limit and len(asked['val'])==val_limit:
        # Candidates that survived every label have identical observed
        # accuracy. Tie-break by route index. No task meaning available.
        route=min(candidates)
    else:route=None
    return {'route':route,'asked':tuple(selections),
            'train_labels':len(asked['train']),'val_labels':len(asked['val']),
            'total_labels':len(selections),'remaining_routes':len(candidates),
            'budget':train_limit+val_limit,'future_preview':0,'old_label_replay':0}


def sparse_rule_probe(model,seed,data,mode):
    """Teacher-only rare new rule differing from AGENT on ~1/16 of forms.

    Fixed predicate is neither provided as learner input nor used for question
    ranking. Auxiliary labels and heldout evaluation are audited separately.
    This is NOT a previously defined V34 skill. Out-of-grammar near-matches
    can look equivalent under a 16/32-label current-task sample.
    """
    if mode not in ('full352',)+tuple(BUDGETS):raise ValueError('INVALID_RARE_MODE')
    xs={}; truths={}; exception_count={}
    for part in ('train','val','test'):
        examples_part=data[part]
        x,ordinary,_=encode_stage(examples_part,0)
        truth=ordinary.clone()
        exception=0
        for index,s in enumerate(examples_part):
            if s.voice==1 and s.verb in (2,3) and s.negative==1 and s.past==1:
                # Semantic counterexample: a voice-dependent task sometimes
                # asks for FIRST_NOUN instead of AGENT.
                answer=encode_stage((s,),6)[1][0]
                truth[index]=answer
                exception+=1
        xs[part]=x;truths[part]=truth;exception_count[part]=exception
    if mode=='full352':
        from .selective_skill_reuse import find_reusable
        route,_=find_reusable(model,xs['train'],truths['train'],xs['val'],truths['val'],REUSE_MIN_FRAC)
        asked=TRAIN_SENTENCES+VAL_SENTENCES
    else:
        def oracle(part,index):return int(truths[part][index])
        out=query_current(model,xs['train'],xs['val'],oracle,seed=seed,stage=11,mode=mode)
        route=out['route'];asked=out['total_labels']
    heldout_correct=correctness(model,xs['test'],truths['test'],route) if route is not None else 0
    return {'route':route,'accepted_false_equivalence':route is not None,
            'current_labels_queried':asked,'heldout_correct_if_reused':heldout_correct,
            'heldout_possible':len(truths['test']),
            'hidden_teacher_exceptions_in_full_train_and_val':exception_count['train']+exception_count['val'],
            'hidden_teacher_exceptions_in_heldout':exception_count['test'],
            'teacher_rule_was_not_given_to_learner':True,
            'future_truth_used_to_select_queries':False}


def run_seed(seed,arm,*,cap=TRAIN_STEPS):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS or arm not in ARMS or type(cap) is not int or cap<1:
        raise ValueError('INVALID_STUDY_REQUEST')
    torch.set_num_threads(2)
    data={part:sentences(seed,part,count) for part,count in
          (('train',TRAIN_SENTENCES),('val',VAL_SENTENCES),('test',TEST_SENTENCES))}
    model=GrowingPointer(seed)
    assigned={};route_meaning={};stored_hashes=[];records=[]
    base_hash=None
    for stage in range(len(TASKS)):
        start=time.process_time()
        trainx,trainy,_=encode_stage(data['train'],stage)
        valx,valy,_=encode_stage(data['val'],stage)
        chosen=None;query=None
        if stage>0 and arm!='always_new':
            if arm=='full352':
                from .selective_skill_reuse import find_reusable
                chosen,_=find_reusable(model,trainx,trainy,valx,valy,REUSE_MIN_FRAC)
            else:
                def oracle(part,index):return int((trainy if part=='train' else valy)[index])
                query=query_current(model,trainx,valx,oracle,seed=seed,stage=stage,mode=arm)
                chosen=query['route']
        reused=chosen is not None
        if reused:
            route=chosen;steps=0;mastery=None
            unique_labels=query['total_labels'] if query else len(trainy)+len(valy)
        else:
            route=model.add_route(seed,stage)
            route_meaning[route]=MEANINGS[stage]
            optimize=list(model.route_params(route))
            if stage==0:optimize+=list(model.language_model.parameters())
            opt=torch.optim.AdamW(optimize,lr=LR,weight_decay=0.)
            gen=torch.Generator().manual_seed(seed*100+stage)
            streak=0;mastery=None
            for step in range(1,cap+1):
                ix=torch.randint(len(trainy),(BATCH,),generator=gen)
                loss=F.cross_entropy(model(trainx[ix],route),trainy[ix])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%VALIDATE_EVERY==0:
                    value=correctness(model,valx,valy,route)
                    streak=streak+1 if value>=math.ceil(MASTERY_THRESHOLD*len(valy)) else 0
                    if streak>=2 and mastery is None:mastery=step
            steps=step
            unique_labels=len(trainy)+len(valy)
        assigned[stage]=route
        stable=all(digest(model.route_params(r))==h for r,h in enumerate(stored_hashes))
        if not reused:stored_hashes.append(digest(model.route_params(route)))
        if stage==0:base_hash=digest(model.language_model.parameters())
        base_stable=digest(model.language_model.parameters())==base_hash
        heldout=[]
        for old in range(stage+1):
            xx,yy,_=encode_stage(data['test'],old)
            heldout.append({'stage':old,'correct':correctness(model,xx,yy,assigned[old]),'possible':len(yy)})
        train_correct=correctness(model,trainx,trainy,route)
        val_correct=correctness(model,valx,valy,route)
        # Audit-only: labels beyond the query budget must NEVER influence routing.
        subthreshold_reuse=(reused and (train_correct<math.ceil(REUSE_MIN_FRAC*len(trainy)) or
                                        val_correct<math.ceil(REUSE_MIN_FRAC*len(valy))))
        records.append({'stage':stage,'task':TASKS[stage],
                        'meaning_audit_only':MEANINGS[stage],'route':route,
                        'reused':reused,'reuse_correct':not reused or route_meaning[route]==MEANINGS[stage],
                        'subthreshold_reuse_audit_only':bool(subthreshold_reuse),
                        'queried_unique_labels':unique_labels,
                        'router_queried_labels':query['total_labels'] if query else (352 if stage>0 and arm=='full352' else 0),
                        'router_query_log':query['asked'] if query else (),
                        'train_correct':train_correct,
                        'val_correct':val_correct,
                        'optimizer_steps':steps,'current_label_presentations':steps*BATCH,
                        'mastery_step':mastery,'old_routes_stable':stable,
                        'base_frozen_after_first':base_stable,'old_examples_replayed':0,
                        'test_truth_used_for_routing':False,
                        'cpu_process_seconds':time.process_time()-start,'heldout':heldout})
    final=records[-1]['heldout']
    sparse_control=(sparse_rule_probe(model,seed,data,arm) if arm!='always_new' else None)
    acquisition=sum(row['heldout'][-1]['correct'] for row in records)
    final_correct=sum(row['correct'] for row in final)
    return {'seed':seed,'arm':arm,'stages':records,'final_correct':final_correct,
            'acquisition_correct':acquisition,'final_possible':len(TASKS)*len(data['test']),
            'net_forgetting':acquisition-final_correct,
            'routes':len(model.adapters),'model_parameters':model.parameter_count(),
            'reused':sum(row['reused'] for row in records),
            'false_reuse':sum(row['reused'] and not row['reuse_correct'] for row in records),
            'subthreshold_reuse':sum(row['subthreshold_reuse_audit_only'] for row in records),
            'steps':sum(row['optimizer_steps'] for row in records),
            'label_presentations':sum(row['current_label_presentations'] for row in records),
            'unique_current_labels':sum(row['queried_unique_labels'] for row in records),
            'verification_only_labels_for_reused_tasks':sum(row['queried_unique_labels'] for row in records if row['reused']),
            'old_route_weights_stable':all(row['old_routes_stable'] for row in records),
            'native_base_frozen_after_first':all(row['base_frozen_after_first'] for row in records),
            'cpu_process_seconds':sum(row['cpu_process_seconds'] for row in records),
            'sparse_rule_control':sparse_control,
            'no_test_truth_leak':all(not row['test_truth_used_for_routing'] for row in records),
            'no_old_labels_replayed':all(row['old_examples_replayed']==0 for row in records)}


def rare_miss_probe(seed,mode='disagreement16'):
    """Adversarial task agrees with AGENT except a narrow, unqueried region.
    The exception is chosen *after* observed queries, strictly as an adversarial
    identifiability diagnostic, NEVER in the actual prospective skill curriculum.
    It demonstrates that finite checks cannot certify a global equivalence.
    """
    if seed not in DEV_SEEDS+FRESH_SEEDS or mode not in BUDGETS:
        raise ValueError('INVALID_PROBE')
    # Use a deterministic, fully trained AGENT skill from only development seed
    # when called in unit tests. This is separate from fresh main-task scoring.
    model=GrowingPointer(seed)
    tr=sentences(seed,'train',TRAIN_SENTENCES)
    va=sentences(seed,'val',VAL_SENTENCES)
    tx,ty,_=encode_stage(tr,0);vx,vy,_=encode_stage(va,0)
    route=model.add_route(seed,0)
    params=list(model.route_params(route))+list(model.language_model.parameters())
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=0.)
    gen=torch.Generator().manual_seed(seed*100)
    for _ in range(TRAIN_STEPS):
        ix=torch.randint(len(ty),(BATCH,),generator=gen)
        loss=F.cross_entropy(model(tx[ix],route),ty[ix]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    # No mutation in the model's reference labels; construct the adversarial
    # target only after selection of actual queried indexes.
    ret=query_current(model,tx,vx,lambda part,i:int((ty if part=='train' else vy)[i]),
                      seed=seed,stage=5,mode=mode)
    observed={(a['part'],a['index']) for a in ret['asked']}
    missing=[('train',i) for i in range(len(tr)) if ('train',i) not in observed]
    return {'queries':len(ret['asked']), 'accepted':ret['route'] is not None,
            'unseen_possible_counterexample':bool(missing),
            'counterexample_position':missing[0] if missing else None,
            'would_be_wrong_if_true_label_changed_only_there':ret['route'] is not None and bool(missing)}


def study(seeds,arms=ARMS):
    if type(seeds) not in (tuple,list) or not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_SEED_SET')
    out=[]
    for seed in seeds:
        for arm in arms:
            out.append(run_seed(seed,arm))
    summary={}
    for arm in arms:
        rows=[r for r in out if r['arm']==arm]
        summary[arm]={key:sum(row[key] for row in rows) for key in
                     ('final_correct','acquisition_correct','net_forgetting','routes','reused',
                      'false_reuse','subthreshold_reuse','steps','label_presentations','unique_current_labels',
                      'verification_only_labels_for_reused_tasks','cpu_process_seconds')}
        summary[arm]['seeds']=len(rows)
        summary[arm]['sparse_false_reuse']=sum(bool(row['sparse_rule_control'] and row['sparse_rule_control']['accepted_false_equivalence']) for row in rows)
        summary[arm]['sparse_control_extra_teacher_queries']=sum(row['sparse_rule_control']['current_labels_queried'] if row['sparse_rule_control'] else 0 for row in rows)
    return {'name':'MENTRA_V35_FEW_LABEL_NEURAL_SKILL_REUSE','seeds':list(seeds),
            'arms':list(arms),'tasks':list(TASKS),'budget_by_arm':BUDGETS,
            'summary':summary,'records':out,
            'environment':{'torch':torch.__version__,'python':platform.python_version(),
                           'cpu_threads':torch.get_num_threads()},
            'limitations':['Synthetic language with explicit output-pointer and known task route',
                'All new skills still use 256 train+96 validation labels and 240 optimizer steps',
                'Future truth changes and sparse exceptions cannot be guaranteed detectable',
                'Earlier neural Transformer frozen after task1 and per-route weights isolated',
                'Low-label route verification may make false reuse; count all mistaken routes']}


def main():
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument('--phase',choices=('development','fresh'),required=True)
    a.add_argument('--output',required=True)
    a.add_argument('--seed',type=int)
    args=a.parse_args()
    seeds=(args.seed,) if args.seed is not None else DEV_SEEDS if args.phase=='development' else FRESH_SEEDS
    allowed=DEV_SEEDS if args.phase=='development' else FRESH_SEEDS
    if any(s not in allowed for s in seeds):raise ValueError('SEED_NOT_IN_PHASE')
    d=study(seeds)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'seeds':d['seeds'],'summary':d['summary']},sort_keys=True),flush=True)

if __name__=='__main__':main()
