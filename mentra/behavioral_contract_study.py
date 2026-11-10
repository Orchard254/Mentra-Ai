"""V37 finite-input contract audit using perfect frozen AGENT *proxy* outputs.

This is NOT a trained MentraLM experiment, not neural transfer, and not
model-acquisition evidence. Teacher functions are evaluated only in callbacks;
held-out truth and complete-pool quality are audited AFTER routing decisions.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import json
import random
from pathlib import Path
from .behavioral_contract import ReuseContract, verify_reuse, guard_inference

DEV_SEEDS=(57001,57002,57003)
FRESH_SEEDS=(57101,57102,57103,57104,57105)
CASES=('REPEAT','FORM_EXCEPTION','NOUN_EXCEPTION','UNSEEN_NOUN','UNSEEN_VOICE','FUTURE_TRUTH_SHIFT')
ARMS=('quality96','exact','full96')

@dataclass(frozen=True)
class Ex:
    agent:int
    patient:int
    verb:int
    voice:int
    neg:int
    past:int
    def tokens(self):
        a,b=(self.agent,self.patient) if self.voice==0 else (self.patient,self.agent)
        return (1,2 if self.voice==0 else 3,16+a,24+self.verb,16+b,
                5 if self.neg else 4,7 if self.past else 6,8)


def dataset(seed,split):
    if seed not in DEV_SEEDS+FRESH_SEEDS or split not in ('train','val','test'):
        raise ValueError('INVALID_SEED_SPLIT')
    offsets=list(range(1,8));random.Random(f'MENTRA_V37_OFFSETS|{seed}').shuffle(offsets)
    index={'train':offsets[:4],'val':offsets[4:5],'test':offsets[5:]}
    pairs=[(a,(a+d)%8) for d in index[split] for a in range(8)]
    need={'train':256,'val':96,'test':128}[split]//len(pairs)
    rng=random.Random(f'MENTRA_V37_SAMPLES|{seed}|{split}')
    out=[]
    for a,b in pairs:
        choices=[Ex(a,b,v,voice,neg,past) for v,voice,neg,past
                 in product(range(4),range(2),range(2),range(2))]
        rng.shuffle(choices)
        out.extend(choices[:need])
    rng.shuffle(out)
    return tuple(out)


def form(x):return (x[1],x[3],x[5],x[6])


def select_32(inputs,seed):
    """Fixed unlabeled 32-form schedule; never uses teacher/predicted labels."""
    rng=random.Random(f'MENTRA_V37_COVER|{seed}')
    groups={split:{} for split in ('train','val')}
    for split,rows in inputs.items():
        for i,x in enumerate(rows):groups[split].setdefault(form(x),[]).append(i)
    available=[f for f in groups['val'] if f in groups['train']]
    if len(available)<8 or len(groups['train'])!=32:raise ValueError('INSUFFICIENT_GRAMMAR_COVERAGE')
    available.sort();rng.shuffle(available)
    chosen_val=set(available[:8])
    chosen_train=[f for f in sorted(groups['train']) if f not in chosen_val]
    selection={}
    for split,forms in (('train',chosen_train),('val',available[:8])):
        selection[split]=[]
        for f in forms:
            candidates=list(groups[split][f]);rng.shuffle(candidates)
            selection[split].append(candidates[0])
    assert len(selection['train'])==24 and len(selection['val'])==8
    return selection


def source_agent_pointer(s):return 0 if s.voice==0 else 2

def teacher_pointer(s,case):
    modified=(case=='FORM_EXCEPTION' and s.voice==1 and s.verb in (2,3) and s.neg==1 and s.past==1)
    modified|=(case=='NOUN_EXCEPTION' and s.voice==1 and s.agent==3 and s.neg==1 and s.past==1)
    return (2 if source_agent_pointer(s)==0 else 0) if modified else source_agent_pointer(s)


def run_case(seed,case,arm):
    if seed not in DEV_SEEDS+FRESH_SEEDS or case not in CASES or arm not in ARMS:
        raise ValueError('INVALID_EXPERIMENT_CONFIGURATION')
    sets={split:dataset(seed,split) for split in ('train','val','test')}
    inputs={split:[e.tokens() for e in sets[split]] for split in ('train','val')}
    if case=='UNSEEN_NOUN':
        inputs['train'][0]=(1,2,28,24,17,4,6,8)
    elif case=='UNSEEN_VOICE':
        inputs['val'][0]=(1,13,16,24,17,4,6,8)
    preds={split:[source_agent_pointer(s) for s in sets[split]] for split in ('train','val')}
    chosen=select_32({k:[e.tokens() for e in v] for k,v in sets.items() if k!='test'},seed)
    asked=[]
    def teacher(part,i):
        asked.append((part,i))
        return teacher_pointer(sets[part][i],case)
    if arm=='full96':
        # A deliberately expensive 96% threshold reference, with full label inspection.
        if case in ('UNSEEN_NOUN','UNSEEN_VOICE'):
            decision='EXPAND_REPRESENTATION';reason='UNSUPPORTED_DOMAIN'
        else:
            scores={part:sum(teacher(part,i)==preds[part][i] for i in range(len(preds[part])))
                    for part in ('train','val')}
            decision='REUSE' if all(scores[p]/len(preds[p])>=.96 for p in scores) else 'LEARN_NEW'
            reason='FULL_QUALITY_REFERENCE'
        cert=None
    else:
        r=verify_reuse(inputs=inputs,predicted=preds,teacher=teacher,selection=chosen,
                      contract=ReuseContract('quality' if arm=='quality96' else 'exact'),
                      independent_seed=f'{seed}|stage11',)
        decision=r['decision'];reason=r['reason'];cert=r['certificate']
    if len(asked)!=len(set(asked)):
        raise AssertionError('DUPLICATE_ANNOTATION')
    actual={split:sum(teacher_pointer(s,case)!=source_agent_pointer(s) for s in sets[split])
            for split in ('train','val','test')}
    future_errors=(sum(source_agent_pointer(s)!=2 for s in sets['test'])
                   if case=='FUTURE_TRUTH_SHIFT' else actual['test'])
    # Structural OOD refusal on an unseen input applies even after past acceptance.
    ood_guard=guard_inference((1,2,28,24,17,4,6,8)) if case=='UNSEEN_NOUN' else (
        guard_inference((1,13,16,24,17,4,6,8)) if case=='UNSEEN_VOICE' else None)
    return {'seed':seed,'case':case,'arm':arm,'decision':decision,'reason':reason,
            'labels_queried':len(asked),'projected_main_unique_labels_if_new':(
                None if decision=='EXPAND_REPRESENTATION' else (len(asked) if decision=='REUSE' else 352)),
            'truth_mismatches_audit_only':actual,
            'potential_heldout_wrong_if_reused':future_errors,
            'accepts_not_exact':bool(decision=='REUSE' and (sum(actual.values())>0 or future_errors>0)),
            'ood_guard':ood_guard,'certificate':cert,
            'frozen_proxy_not_native_neural_model':True,
            'used_future_truth_in_selection':False,'optimizer_steps':0}


def study(seeds):
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_STUDY_SEEDS')
    records=[run_case(seed,case,arm) for seed in seeds for case in CASES for arm in ARMS]
    summary={arm:{case:{
        'reuse':sum(x['decision']=='REUSE' for x in records if x['case']==case and x['arm']==arm),
        'learn_new':sum(x['decision']=='LEARN_NEW' for x in records if x['case']==case and x['arm']==arm),
        'expand_representation':sum(x['decision']=='EXPAND_REPRESENTATION' for x in records if x['case']==case and x['arm']==arm),
        'false_exact_claims_if_mislabeled':sum(x['accepts_not_exact'] for x in records if x['case']==case and x['arm']==arm),
        'labels_queried':sum(x['labels_queried'] for x in records if x['case']==case and x['arm']==arm),
    } for case in CASES} for arm in ARMS}
    return {'study':'MENTRA_V37_FINITE_BEHAVIORAL_CONTRACT_OFFLINE_AUDIT',
            'seeds':list(seeds),'arms':list(ARMS),'cases':list(CASES),
            'source_kind':'perfect frozen AGENT pointer proxy, not trained MentraLM',
            'summary':summary,'records':records,
            'limitations':['finite 8-noun 4-verb teacher-crafted grammar','no neural training or shared-weight learning',
                           'known vocabulary guard is supplied, not learned','quality certificate is not exact',
                           'future truth drift remains unobservable without new trustworthy evidence']}


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('dev','fresh'),required=True)
    p.add_argument('--output',required=True);args=p.parse_args()
    d=study(DEV_SEEDS if args.phase=='dev' else FRESH_SEEDS)
    dest=Path(args.output);dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'seeds':d['seeds'],'summary':d['summary']},sort_keys=True),flush=True)
if __name__=='__main__':main()
