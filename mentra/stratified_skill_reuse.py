"""V36: grammar-stratified, current-label-only verification of reusable neural skills.

Finite synthetic language; the grammar attributes are supplied by a human.
A 32-label allocation covers all observed (voice,verb,negation,tense) cells
across train and validation. The router never sees task meaning, hidden labels,
future outputs, or the negative-control predicates when choosing queries.

A higher-budget 64-label arm queries additional examples to reduce reliance on
single witnesses per stratum. Neither policy guarantees detection of rare
exceptions conditioned on nouns or unobserved conditions.
"""
from __future__ import annotations
import math
import random
import time
import json
import platform
from pathlib import Path
from itertools import product
import torch
from torch.nn import functional as F
from .active_skill_reuse import _predictions
from .compositional_language import Sentence, TRAIN_SENTENCES, VAL_SENTENCES, TEST_SENTENCES, BATCH, LR, VALIDATE_EVERY, MASTERY_THRESHOLD
from .selective_skill_reuse import (GrowingPointer, TASKS, MEANINGS, TRAIN_STEPS, REUSE_MIN_FRAC,
                                     encode_stage, correctness, digest, find_reusable)

DEV_SEEDS=(56701,56702,56703)
FRESH_SEEDS=(56801,56802,56803,56804,56805)
ALL_SEEDS=DEV_SEEDS+FRESH_SEEDS
ARMS=('full352','full_strict','random32','disagreement32','stratified32','stratified64','certified96')
EXISTING=('full352','random32','disagreement32')
SPLITS={'stratified32':(24,8),'stratified64':(48,16)}
# 32 covariate cells fixed *before* any label / teacher truth is consulted.
ALL_FORMS=tuple(product(range(2),range(4),range(2),range(2)))


def partition(seed):
    if type(seed) is not int or seed not in ALL_SEEDS:raise ValueError('INVALID_SEED')
    # Duplicate exact V35 partition recipe with V36 registered seeds
    offsets=list(range(1,8))
    random.Random(f'MENTRA_V35_OFFSETS|{seed}').shuffle(offsets)
    mk=lambda ds:tuple((a,(a+d)%8) for d in ds for a in range(8))
    return {'train':mk(offsets[:4]),'val':mk(offsets[4:5]),'test':mk(offsets[5:]),'depends_on_teacher':False}


def dataset(seed,part,count):
    if seed not in ALL_SEEDS or part not in ('train','val','test') or count%len(partition(seed)[part]):
        raise ValueError('INVALID_DATASET')
    result=[]
    rng=random.Random(f'MENTRA_V35_SAMPLES|{seed}|{part}')
    pairs=partition(seed)[part]
    for a,b in pairs:
        choices=[Sentence(a,b,v,voice,neg,past) for v,voice,neg,past in product(range(4),range(2),range(2),range(2))]
        rng.shuffle(choices)
        result.extend(choices[:count//len(pairs)])
    rng.shuffle(result)
    return tuple(result)


def gram(x):
    # Tokens before query: voice pos1, verb pos3, negation pos5, tense pos6.
    return (int(x[1])==3,int(x[3])-24,int(x[5])==5,int(x[6])==7)


def _schedule(train_x,val_x,seed,stage,train_cap,val_cap, predictions):
    """Construct coverage schedule from UNLABELED inputs and frozen predictions.

    Reserve 8 validation-available forms before choosing train forms, so 24+8
    cover all 32 grammar cells when the train pool includes all 32.
    Additional 32 queries (64 arm) sample second witnesses in varying noun
    contexts. No hidden negative-control rule is used in this schedule.
    """
    rng=random.Random(f'MENTRA_V36_COVER|{seed}|{stage}|{train_cap}|{val_cap}')
    xs={'train':train_x,'val':val_x}
    groups={part:{form:[] for form in ALL_FORMS} for part in xs}
    for part,xx in xs.items():
        for i,row in enumerate(xx):groups[part][gram(row)].append(i)
    available_val=[f for f in ALL_FORMS if groups['val'][f]]
    if len(available_val)<8 or any(not groups['train'][f] for f in ALL_FORMS):
        return None,{'reason':'MISSING_GRAMMAR_FORMS','available_train':sum(bool(groups['train'][f]) for f in ALL_FORMS),'available_val':len(available_val)}
    rng.shuffle(available_val)
    reserved=set(available_val[:8])
    required_train=[f for f in ALL_FORMS if f not in reserved]
    assert len(required_train)==24
    # Precompute only route disagreement; no teacher labels or hidden rules.
    def pick(part,form,already):
        possibilities=[i for i in groups[part][form] if i not in already]
        if not possibilities:return None
        # one-witness per form across 32 distinct strata, choose witness with
        # maximal variation among existing frozen routes (not teacher truth).
        rng.shuffle(possibilities)
        def score(i):
            vals=[p[i] for p in predictions[part]]
            return len(set(vals))
        return max(possibilities,key=score)
    selected={'train':[],'val':[]}
    for f in required_train:
        i=pick('train',f,set(selected['train']))
        if i is None:return None,{'reason':'FAILED_TRAIN_FORM'}
        selected['train'].append(i)
    for f in available_val[:8]:
        i=pick('val',f,set(selected['val']))
        if i is None:return None,{'reason':'FAILED_VALIDATION_FORM'}
        selected['val'].append(i)
    if train_cap>24:
        # Spread extras over 24 different forms, prioritizing different nouns.
        forms=required_train[:];rng.shuffle(forms)
        for f in forms:
            if len(selected['train'])>=train_cap:break
            i=pick('train',f,set(selected['train']))
            if i is not None:selected['train'].append(i)
        if len(selected['train'])<train_cap:
            other=[i for i in range(len(train_x)) if i not in set(selected['train'])]
            rng.shuffle(other);selected['train'].extend(other[:train_cap-len(selected['train'])])
    if val_cap>8:
        forms=available_val[8:]+available_val[:8]
        rng.shuffle(forms)
        for f in forms:
            if len(selected['val'])>=val_cap:break
            i=pick('val',f,set(selected['val']))
            if i is not None:selected['val'].append(i)
        if len(selected['val'])<val_cap:
            other=[i for i in range(len(val_x)) if i not in set(selected['val'])]
            rng.shuffle(other);selected['val'].extend(other[:val_cap-len(selected['val'])])
    assert len(selected['train'])==train_cap and len(selected['val'])==val_cap
    return selected,{'reason':'COVERAGE_32_FORMS','form_coverage':len({gram(xs[part][i]) for part in selected for i in selected[part]})}


def verify_grammar(model,train_x,val_x,teacher,*,seed,stage,mode):
    """Teacher-blind query scheduler: teacher(part,index) called ONLY for chosen items.

    No future test coordinates/labels and no old task labels are stored.
    Routing requires zero observed errors in both train and validation.
    All 32 grammatical forms must be represented across both splits even if
    an adapter is otherwise perfect. Inability to achieve coverage -> abstain.
    """
    if mode not in SPLITS or seed not in ALL_SEEDS or stage<1 or not model.adapters:
        raise ValueError('INVALID_QUERY_PARAMETERS')
    a,b=SPLITS[mode]
    prediction={part:_predictions(model,x) for part,x in (('train',train_x),('val',val_x))}
    schedule,diagnostic=_schedule(train_x,val_x,seed,stage,a,b,prediction)
    if schedule is None:
        return {'route':None,'asked':(),'total_labels':0,'reason':'REFUSE_NO_COVERAGE',
                'grammar_cells':0,'future_preview':0,'old_label_replay':0}
    possible=set(range(len(model.adapters)))
    asked=[];forms=set()
    for part in ('train','val'):
        for i in schedule[part]:
            if not possible:break
            target=int(teacher(part,i))
            if target not in range(5):raise ValueError('OUT_OF_POINTER_LABELS')
            asked.append({'part':part,'index':i,'label':target})
            forms.add(gram((train_x if part=='train' else val_x)[i]))
            possible={r for r in possible if prediction[part][r][i]==target}
    route=min(possible) if possible and len(forms)==32 and len(asked)==a+b else None
    return {'route':route,'asked':tuple(asked),'total_labels':len(asked),
            'grammar_cells':len(forms),'reason':'COVERAGE_32_FORMS' if route is not None else
              'REFUSE_INSUFFICIENT_OR_CONTRADICTED',
            'future_preview':0,'old_label_replay':0}




def certificate_sample_size(population, forbidden_errors, alpha=0.025):
    """Exact finite-population zero-error test; conditional on existing probes.

    If a route has >=forbidden_errors in this *remaining* known evaluation
    population, a uniform subset of n labels misses every error with
    probability at most alpha. This is NOT a statement about unseen words,
    other tasks or changes after verification.
    """
    if not (type(population) is int and type(forbidden_errors) is int and
            1<=forbidden_errors<=population and 0<alpha<1):
        raise ValueError('INVALID_CERTIFICATE_PARAMETERS')
    p=1.0
    for n in range(1,population+1):
        if n>population-forbidden_errors: return n
        p*=((population-forbidden_errors)-(n-1))/(population-(n-1))
        if p<=alpha:return n
    raise RuntimeError('UNREACHABLE_CERTIFICATE')


def verify_certified(model,tx,vx,teacher,*,seed,stage):
    """Select on 32 structured labels, certify on independent random labels.

    One route chosen before certification; extra questions are randomized
    independently of route-selection labels. Bonferroni alpha .025 per train
    and validation split yields <=.05 conditional false acceptance of any route
    whose true known-pool accuracy violates either 96% V34 criterion, provided
    all labels are truthful and static and the independent random generator
    samples without replacement. Not a semantic equivalence or OOD guarantee.
    """
    selected=verify_grammar(model,tx,vx,teacher,seed=seed,stage=stage,mode='stratified32')
    if selected['route'] is None:return {**selected,'certificate':False,'sample_bound':None}
    route=selected['route']
    asked={'train':set(),'val':set()}
    for q in selected['asked']:asked[q['part']].add(q['index'])
    # Threshold ceil(.96*N): 10 errors in 256 and 3 errors in 96 still pass;
    # for >=11/4 errors a no-error acceptance must be rare <=0.05 total.
    n_train=certificate_sample_size(len(tx)-len(asked['train']),11,0.025)
    n_val=certificate_sample_size(len(vx)-len(asked['val']),4,0.025)
    rng=random.Random(f'MENTRA_V36_CERT_RANDOM|{seed}|{stage}')
    trace=list(selected['asked']);valid=True
    for part,xx,need in (('train',tx,n_train),('val',vx,n_val)):
        remaining=[i for i in range(len(xx)) if i not in asked[part]]
        rng.shuffle(remaining)
        # Frozen model outputs are unknown to teacher until selected query.
        prediction=_predictions(model,xx)[route]
        for i in remaining[:need]:
            target=int(teacher(part,i))
            trace.append({'part':part,'index':i,'label':target})
            if prediction[i]!=target:
                valid=False
                break
        if not valid:break
    return {'route':route if valid else None,'asked':tuple(trace),'total_labels':len(trace),
            'grammar_cells':selected['grammar_cells'],'certificate':valid,
            'sample_bound':{'train_extra':n_train,'validation_extra':n_val,
                            'alpha_one_sided_each':0.025,'target_reference_accuracy':0.96},
            'future_preview':0,'old_label_replay':0,
            'reason':'CERTIFIED_FINITE_POOL' if valid else 'CERTIFICATE_REJECTED'}

def _legacy_query(model,tx,vx,teacher,*,seed,stage,mode):
    """Reference V35 32-label routine, copied with seed set updated only.

    Each oracle call happens after the question is selected; the full target
    array is never consumed by this selector.
    """
    if mode not in ('random32','disagreement32'):
        raise ValueError('INVALID_REFERENCE_QUERY')
    predictions={'train':_predictions(model,tx),'val':_predictions(model,vx)}
    candidates=set(range(len(model.adapters)))
    selected=[];seen=set()
    rng=random.Random(f'MENTRA_V35_RANDOM|{seed}|{stage}|{mode}')
    for part,limit,xx in (('train',24,tx),('val',8,vx)):
        perm=list(range(len(xx)));rng.shuffle(perm)
        for _ in range(limit):
            if not candidates:break
            if mode=='random32':i=perm.pop(0)
            else:
                def merit(i):
                    outcomes=[predictions[part][r][i] for r in sorted(candidates)]
                    disagreement=1-sum((outcomes.count(v)/len(outcomes))**2 for v in set(outcomes))
                    # V35 grammatical-feature coverage, verb/voice/polarity/tense and noun.
                    xxrow=xx[i]
                    features=((1,int(xxrow[1])),(2,int(xxrow[3])),(3,int(xxrow[5])),
                              (4,int(xxrow[6])),(5,int(xxrow[2])),(6,int(xxrow[4])))
                    novel=sum((8 if name==1 else 3 if name in (2,3,4) else 1)
                              for name,value in features if (name,value) not in seen)
                    return disagreement*50+novel
                i=max(perm,key=merit);perm.remove(i)
            target=int(teacher(part,i))
            selected.append({'part':part,'index':i,'label':target})
            row=xx[i];seen.update(((1,int(row[1])),(2,int(row[3])),(3,int(row[5])),
                                 (4,int(row[6])),(5,int(row[2])),(6,int(row[4]))))
            candidates={r for r in candidates if predictions[part][r][i]==target}
    route=min(candidates) if candidates and len(selected)==32 else None
    return {'route':route,'asked':tuple(selected),'total_labels':len(selected),
            'grammar_cells':len({gram((tx if x['part']=='train' else vx)[x['index']]) for x in selected}),
            'reason':'LEGACY_V35_32', 'future_preview':0,'old_label_replay':0}

def _control(model,seed,ds,mode,rule):
    """One teacher-only task near AGENT; current evidence can miss exception.

    Neither rule name nor its predicate is passed to verify_grammar.
    Test labels are evaluation only. Use separate AUXILIARY annotation budget.
    """
    xs={};targets={};changed={}
    for part in ('train','val','test'):
        xx,yy,_=encode_stage(ds[part],0)
        y=yy.clone();diff=0
        for i,s in enumerate(ds[part]):
            old=s.agent
            new=s.patient
            if rule=='form':predicate=s.voice==1 and s.verb in (2,3) and s.negative==1 and s.past==1
            elif rule=='noun':predicate=s.voice==1 and s.agent==3 and s.negative==1 and s.past==1
            else:raise ValueError('INVALID_TEACHER_ONLY_RULE')
            if predicate:
                # Different noun always changes which pointer should be copied.
                y[i]=int((xx[i,2:7]==(16+new)).long().argmax(-1))
                diff+=1
        xs[part]=xx;targets[part]=y;changed[part]=diff
    def label_callback(part,i):return int(targets[part][i])
    if mode=='certified96':
        observed=verify_certified(model,xs['train'],xs['val'],label_callback,seed=seed,stage=11)
        chosen=observed['route'];queried=observed['total_labels'];cells=observed['grammar_cells']
    elif mode in SPLITS:
        observed=verify_grammar(model,xs['train'],xs['val'],label_callback,
                                seed=seed,stage=11,mode=mode)
        chosen=observed['route'];queried=observed['total_labels'];cells=observed['grammar_cells']
    elif mode in ('random32','disagreement32'):
        observed=_legacy_query(model,xs['train'],xs['val'],label_callback,seed=seed,stage=11,mode=mode)
        chosen=observed['route'];queried=observed['total_labels'];cells=observed['grammar_cells']
    elif mode in ('full352','full_strict'):
        chosen,_=find_reusable(model,xs['train'],targets['train'],xs['val'],targets['val'],
                              1.0 if mode=='full_strict' else REUSE_MIN_FRAC)
        queried=len(targets['train'])+len(targets['val']);cells=32
    else:raise ValueError('UNKNOWN_MODE')
    truth=targets['test'];testx=xs['test']
    return {'accepted_false_equivalence':chosen is not None,
            'route':chosen,'queried_labels':queried,'grammar_cells_covered':cells,
            'heldout_correct_if_reused':correctness(model,testx,truth,chosen) if chosen is not None else None,
            'heldout_possible':len(truth),
            'train_truth_changes':changed['train'],'val_truth_changes':changed['val'],
            'test_truth_changes':changed['test'],
            'teacher_only_rule':rule,'teacher_rule_exposed_to_selector':False}


def run_seed(seed,arm,*,cap=TRAIN_STEPS):
    if type(seed) is not int or seed not in ALL_SEEDS or arm not in ARMS or type(cap) is not int or cap<1:
        raise ValueError('INVALID_STUDY_ARGUMENT')
    torch.set_num_threads(2)
    data={part:dataset(seed,part,n) for part,n in (('train',TRAIN_SENTENCES),('val',VAL_SENTENCES),('test',TEST_SENTENCES))}
    model=GrowingPointer(seed)
    assigned={};route_meaning={};route_hashes=[];records=[];source_hash=None
    for stage in range(len(TASKS)):
        start=time.process_time()
        tx,ty,_=encode_stage(data['train'],stage)
        vx,vy,_=encode_stage(data['val'],stage)
        if stage and (arm in SPLITS or arm=='certified96'):
            def teacher(part,i):return int((ty if part=='train' else vy)[i])
            choice=(verify_certified(model,tx,vx,teacher,seed=seed,stage=stage)
                    if arm=='certified96' else
                    verify_grammar(model,tx,vx,teacher,seed=seed,stage=stage,mode=arm))
            picked=choice['route']
        elif stage and arm in ('full352','full_strict'):
            picked,_=find_reusable(model,tx,ty,vx,vy,
                                    1.0 if arm=='full_strict' else REUSE_MIN_FRAC)
            choice={'total_labels':352,'grammar_cells':32,'asked':(), 'reason':'FULL_REFERENCE'}
        elif stage and arm in ('random32','disagreement32'):
            choice=_legacy_query(model,tx,vx,lambda part,i:int((ty if part=='train' else vy)[i]),
                                 seed=seed,stage=stage,mode=arm)
            picked=choice['route']
        else: picked=None;choice={'total_labels':0,'grammar_cells':0,'asked':(), 'reason':'FIRST'}
        reused=picked is not None
        if reused:
            route=picked;steps=0;mastery=None
            unique=choice['total_labels']
        else:
            route=model.add_route(seed,stage);route_meaning[route]=MEANINGS[stage]
            optparams=list(model.route_params(route))
            if stage==0:optparams+=list(model.language_model.parameters())
            opt=torch.optim.AdamW(optparams,lr=LR,weight_decay=0)
            rng=torch.Generator().manual_seed(seed*100+stage)
            streak=0;mastery=None
            for step in range(1,cap+1):
                ids=torch.randint(len(ty),(BATCH,),generator=rng)
                loss=F.cross_entropy(model(tx[ids],route),ty[ids])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%VALIDATE_EVERY==0:
                    c=correctness(model,vx,vy,route)
                    streak=streak+1 if c>=math.ceil(MASTERY_THRESHOLD*len(vy)) else 0
                    if streak>=2 and mastery is None:mastery=step
            steps=step;unique=len(ty)+len(vy)
        assigned[stage]=route
        stable=all(digest(model.route_params(i))==hash_ for i,hash_ in enumerate(route_hashes))
        if not reused:route_hashes.append(digest(model.route_params(route)))
        if stage==0:source_hash=digest(model.language_model.parameters())
        unchanged=digest(model.language_model.parameters())==source_hash
        values=[]
        for prev in range(stage+1):
            xx,yy,_=encode_stage(data['test'],prev)
            values.append({'stage':prev,'correct':correctness(model,xx,yy,assigned[prev]),'possible':len(yy)})
        train_score=correctness(model,tx,ty,route);val_score=correctness(model,vx,vy,route)
        records.append({'stage':stage,'task':TASKS[stage],'meaning_audit_only':MEANINGS[stage],
                        'route':route,'reused':reused,'reuse_correct':not reused or route_meaning[route]==MEANINGS[stage],
                        'subthreshold_reuse_audit_only':bool(reused and (train_score<math.ceil(REUSE_MIN_FRAC*len(ty)) or val_score<math.ceil(REUSE_MIN_FRAC*len(vy)))),
                        'queried_unique_labels':unique,'router_queried_labels':choice['total_labels'] if stage else 0,
                        'grammar_coverage':choice['grammar_cells'],'query_positions':choice['asked'],
                        'optimizer_steps':steps,'label_presentations':steps*BATCH,
                        'old_adapter_stable':stable,'base_frozen_after_first':unchanged,
                        'no_old_labels_replayed':True,'no_test_truth_leak':True,
                        'train_correct_audit':train_score,'val_correct_audit':val_score,'heldout':values,
                        'cpu_process_seconds':time.process_time()-start})
    probes={k:_control(model,seed,data,arm,k) for k in ('form','noun')}
    final=records[-1]['heldout']
    return {'seed':seed,'arm':arm,'stages':records,'final_correct':sum(v['correct'] for v in final),
            'final_possible':len(final)*TEST_SENTENCES,
            'acquisition_correct':sum(v['heldout'][-1]['correct'] for v in records),
            'net_forgetting':sum(v['heldout'][-1]['correct'] for v in records)-sum(v['correct'] for v in final),
            'reused':sum(v['reused'] for v in records),
            'wrong_reuse':sum(v['reused'] and not v['reuse_correct'] for v in records),
            'undertrained_reuse':sum(v['subthreshold_reuse_audit_only'] for v in records),
            'routes':len(model.adapters),'parameter_count':model.parameter_count(),
            'steps':sum(v['optimizer_steps'] for v in records),
            'current_labels':sum(v['queried_unique_labels'] for v in records),
            'all_old_adapter_hashes_stable':all(v['old_adapter_stable'] for v in records),
            'native_source_stable':all(v['base_frozen_after_first'] for v in records),
            'cpu_process_seconds':sum(v['cpu_process_seconds'] for v in records),
            'negative_controls':probes}


def study(seeds,arms=ARMS):
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in ALL_SEEDS for s in seeds):
        raise ValueError('INVALID_SEEDS')
    results=[run_seed(seed,arm) for seed in seeds for arm in arms]
    summary={}
    for arm in arms:
        rr=[x for x in results if x['arm']==arm]
        summary[arm]={key:sum(x[key] for x in rr) for key in ('final_correct','final_possible',
          'acquisition_correct','net_forgetting','reused','wrong_reuse','undertrained_reuse',
          'routes','steps','current_labels','cpu_process_seconds')}
        summary[arm].update({
          'form_false_reuse':sum(bool(x['negative_controls']['form']['accepted_false_equivalence']) for x in rr),
          'noun_false_reuse':sum(bool(x['negative_controls']['noun']['accepted_false_equivalence']) for x in rr),
          'fresh_models':len(rr)})
    return {'study':'MENTRA_V36_STRATIFIED_REUSE','seeds':list(seeds),'arms':list(arms),
            'summary':summary,'records':results,
            'registered_form_count':len(ALL_FORMS),
            'limitations':['Human-supplied grammar slots voice/verb/polarity/tense are not learned',
              'No learning in frozen native Transformer after first skill',
              'Current teacher labels on only selected indices; no universal safety guarantee',
              'Full 352 labels paid for new skills; 240 new-adapter optimizer steps unchanged',
              'Noun-specific exceptions and invisible future changes cannot be guaranteed detected'],
            'environment':{'python':platform.python_version(),'torch':torch.__version__,
                           'threads':torch.get_num_threads()}}


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('dev','fresh'),required=True)
    p.add_argument('--seed',type=int);p.add_argument('--output',required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS)
    args=p.parse_args()
    allowed=DEV_SEEDS if args.phase=='dev' else FRESH_SEEDS
    seeds=(args.seed,) if args.seed is not None else allowed
    if any(s not in allowed for s in seeds):raise ValueError('SEED_NOT_IN_PHASE')
    d=study(seeds,tuple(args.arms) if args.arms else ARMS)
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(d,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'seeds':d['seeds'],'summary':d['summary']},sort_keys=True),flush=True)
if __name__=='__main__':main()
