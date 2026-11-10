"""V31 DEVELOPMENT: coordinate-wise gradient-conflict consolidation.

New skills update the same shared neural torso; earlier task readouts are frozen.
Online protection stores only 2x1024 floats, no earlier-task example labels.
The frozen source transformer, hand-defined tasks and explicit routing remain
strong artificial scaffolding. This does not prove open-ended neural learning.
"""
from __future__ import annotations
import argparse
import json
import random
import time
from hashlib import sha256
from pathlib import Path

import torch
from torch.nn import functional as F
from .neural_continual import (
    STATES, CFG, MentraLM, digest_module, feature_bank, learn_source,
    source_accuracy, SKILLS, target, RoutedMultiHead, routed_score,
    routed_jacobians, STEPS, BATCH, LR, EWC_STRENGTH,
)

DEV_SEEDS = (55001,55002,55003,55004,55005)
FRESH_SEEDS = (55101,55102,55103,55104,55105)
# Different from dev/fresh; use ONLY for baseline implementation identity test.
IDENTITY_SEED = 54701
ARMS = ('ewc_baseline','diverse8','conflict_soft','conflict_strong','conflict_only')
CONFLICT_SCALE = {'conflict_soft':(1.2,0.8),
                  'conflict_strong':(1.5,0.5),
                  'conflict_only':(1.0,0.0)}


def split(seed, skill):
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS + (IDENTITY_SEED,):
        raise ValueError('UNREGISTERED_SEED')
    if type(skill) is not int or skill not in range(5):
        raise ValueError('INVALID_SKILL')
    values=list(STATES)
    random.Random(f'MENTRA_V28_SPLIT|{seed}|{skill}').shuffle(values)
    return {'train':tuple(values[:40]),'val':tuple(values[40:48]),
            'test':tuple(values[48:]), 'sha256':sha256(bytes(values)).hexdigest()}


def native_source(seed):
    if seed not in DEV_SEEDS + FRESH_SEEDS + (IDENTITY_SEED,):
        raise ValueError('UNREGISTERED_SEED')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    states=list(STATES)
    random.Random(seed+701).shuffle(states)
    model=MentraLM(CFG)
    source_cost=learn_source(model,states[:48],steps=80,seed=seed)
    source_hash=digest_module(model)
    bank=feature_bank(model,expose_concept=True)
    acc=source_accuracy(model,STATES)[0]
    return model,bank,source_cost,source_hash,acc


def _diverse_states(bank, train):
    x=bank[torch.tensor(train,dtype=torch.long)]
    chosen=[0]
    while len(chosen)<8:
        old=set(chosen)
        next_id=max((j for j in range(len(train)) if j not in old),
                    key=lambda j:(min(float((x[j]-x[i]).square().sum()) for i in chosen),-train[j]))
        chosen.append(next_id)
    return tuple(train[i] for i in chosen)


def apply_protection(params, importance, anchor_weighted, arm):
    """After *current-only* CE.backward(), add the old sensitivity penalty gradient.

    Normal EWC adds penalty on all coordinates. Conflict arms use sign agreement
    between current CE gradient and importance-weighted anchor restoration.
    Old task targets are absent; only 2*P learned floats persist. This uses
    current task gradients without keeping their historical values.
    """
    if arm not in CONFLICT_SCALE:
        raise ValueError('UNREGISTERED_CONFLICT_ARM')
    flat=torch.cat([p.detach().flatten() for p in params])
    gcur=torch.cat([p.grad.detach().flatten() for p in params])
    anchor=anchor_weighted/importance.clamp_min(1e-8)
    restore=2.0*EWC_STRENGTH*importance*(flat-anchor)
    conflict=(gcur*restore < 0)
    c,a=CONFLICT_SCALE[arm]
    correction=torch.where(conflict,restore*c,restore*a)
    pos=0
    for p in params:
        n=p.numel()
        p.grad.add_(correction[pos:pos+n].view_as(p))
        pos+=n
    return int(conflict.sum()),int((restore.abs()>1e-9).sum())


def run_arm(seed, arm, bank):
    if seed not in DEV_SEEDS + FRESH_SEEDS + (IDENTITY_SEED,) or arm not in ARMS:
        raise ValueError('INVALID_RUN')
    if tuple(bank.shape)!=(64,31):
        raise ValueError('INVALID_FEATURE_BANK')
    torch.manual_seed(seed+909)
    head=RoutedMultiHead()
    shared=tuple(head.shared.parameters())
    P=sum(p.numel() for p in shared)
    importance=torch.zeros(P)
    anchors=torch.zeros(P)
    protected=0
    hashes=[]
    stages=[]
    for skill in range(5):
        partition=split(seed,skill)
        ids=torch.tensor(partition['train'],dtype=torch.long)
        x=bank[ids]
        y=target(ids,skill)
        generator=torch.Generator().manual_seed(seed*100+skill)
        optim=torch.optim.AdamW([*shared,*head.readouts[skill].parameters()],lr=LR,weight_decay=0.)
        before=torch.cat([p.detach().reshape(-1).clone() for p in shared])
        start=time.process_time()
        conflicts=active=0
        mastery=None
        streak=0
        for step in range(1,STEPS+1):
            ix=torch.randint(len(ids),(BATCH,),generator=generator)
            ce=F.cross_entropy(head(x[ix],skill),y[ix])
            if protected and arm in ('ewc_baseline','diverse8'):
                flat=torch.cat([p.reshape(-1) for p in shared])
                optval=anchors/importance.clamp_min(1e-8)
                loss=ce+EWC_STRENGTH*(importance*(flat-optval).square()).sum()
            else:
                loss=ce
            optim.zero_grad(set_to_none=True)
            loss.backward()
            if protected and arm in CONFLICT_SCALE:
                n,m=apply_protection(shared,importance,anchors,arm)
                conflicts+=n
                active+=m
            optim.step()
            if step%10==0:
                validation=routed_score(head,bank,skill,partition['val'])[0]
                streak=streak+1 if validation>=7 else 0
                if mastery is None and streak>=2:
                    mastery=step
        cpu_training=time.process_time()-start
        sample=(_diverse_states(bank,partition['train']) if arm=='diverse8'
                else tuple(partition['train'][:8]))
        start=time.process_time()
        jac=routed_jacobians(head,bank[torch.tensor(sample,dtype=torch.long)],skill)
        fisher=jac.square().mean(dim=1)
        current=torch.cat([p.detach().flatten() for p in shared])
        importance+=fisher
        anchors+=fisher*current
        protected+=1
        importance_cpu=time.process_time()-start
        previous_stable=all(digest_module(head.readouts[i])==h
                            for i,h in enumerate(hashes))
        for p in head.readouts[skill].parameters():p.requires_grad_(False)
        hashes.append(digest_module(head.readouts[skill]))
        after=torch.cat([p.detach().flatten() for p in shared])
        scores=[routed_score(head,bank,prior,split(seed,prior)['test'])[0]
                for prior in range(skill+1)]
        stages.append({'after_skill':SKILLS[skill],
                       'test_score_vector':scores,
                       'train_correct':routed_score(head,bank,skill,partition['train'])[0],
                       'validation_correct':routed_score(head,bank,skill,partition['val'])[0],
                       'first_validation_mastery_step':mastery,
                       'split_sha256':partition['sha256'],
                       'importance_sample_states':sample,
                       'previous_readouts_unchanged':previous_stable,
                       'shared_torso_update_l2':float(torch.linalg.vector_norm(after-before)),
                       'conflicting_coordinate_steps':conflicts,
                       'importance_active_coordinate_steps':active,
                       'training_cpu_sec':cpu_training,
                       'importance_cpu_sec':importance_cpu,
                       'optimizer_steps':STEPS,
                       'current_training_label_presentations':STEPS*BATCH})
    acquisition=sum(x['test_score_vector'][-1] for x in stages)
    final=sum(stages[-1]['test_score_vector'])
    return {'arm':arm,'acquisition_correct':acquisition,'final_correct':final,
            'net_forgotten':acquisition-final,'possible':80,
            'source_labels_replayed_during_new_skill':0,
            'prior_skill_label_rows_retained':0,
            'old_readout_hashes_unchanged':all(s['previous_readouts_unchanged'] for s in stages),
            'shared_torso_updated_after_skill1':all(s['shared_torso_update_l2']>1e-8 for s in stages[1:]),
            'model_parameter_slots':sum(p.numel() for p in head.parameters()),
            'consolidation_memory_floats':2*P,
            'optimizer_steps':5*STEPS,'current_label_presentations':5*STEPS*BATCH,
            'stages':stages}


def run_study(seeds):
    if type(seeds) not in (tuple,list) or not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_SEEDS')
    results=[]
    for seed in seeds:
        source,bank,cost,hash_,acc=native_source(seed)
        experiments=[run_arm(seed,arm,bank) for arm in ARMS]
        results.append({'seed':seed,'native_source_correct_out_of_64':acc,
                        'native_source_sha256':hash_,
                        'native_source_unchanged':digest_module(source)==hash_,
                        'source_training_cost':cost,'arms':experiments})
    summaries={}
    for arm in ARMS:
        xs=[next(z for z in row['arms'] if z['arm']==arm) for row in results]
        summaries[arm]={
            'final_correct':sum(z['final_correct'] for z in xs),
            'acquisition_correct':sum(z['acquisition_correct'] for z in xs),
            'net_forgotten':sum(z['net_forgotten'] for z in xs),
            'cpu_training_seconds':sum(sum(st['training_cpu_sec'] for st in z['stages']) for z in xs),
            'cpu_importance_seconds':sum(sum(st['importance_cpu_sec'] for st in z['stages']) for z in xs),
            'per_seed_final':[z['final_correct'] for z in xs],
            'per_seed_forgotten':[z['net_forgotten'] for z in xs]
        }
    return {'study':'MENTRA_V31_GRADIENT_CONFLICT',
            'seeds':list(seeds),'arms':list(ARMS),
            'summary':summaries,'rows':results,
            'constants':{'strength':EWC_STRENGTH,'optimizer_steps_per_skill':STEPS,
                         'label_presentations_per_skill':STEPS*BATCH,
                         'shared_parameter_count':1024,'model_parameter_count':1354,
                         'importance_anchor_float_count':2048},
            'limitations':[
                'Five predetermined 6-bit Boolean tasks with explicit task routing.',
                'Native MentraLM foundation pretrained and frozen; only small shared torso neural weights adapt.',
                'Old task labels not replayed; previous readouts frozen and per-task heads grow.',
                'Synthetic feature bank includes all 64 unlabeled coordinate combinations.',
                'Coordinate-wise old penalty gradient is not a direct measure of old-task loss gradients.',
                'Five seeded neural source runs are correlated across methods; actual independent units are seeds.',
                'Fixed 220 steps/skill cannot demonstrate falling marginal learning cost.',
            ]}


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--phase',required=True,choices=('development','fresh'))
    cli.add_argument('--output',required=True)
    args=cli.parse_args()
    if args.phase=='fresh' and not Path('docs/research/NATIVE_GRADIENT_CONFLICT_V31_PREREG_2026-11-10.md').is_file():
        raise RuntimeError('MISSING_PROSPECTIVE_PREREG')
    data=run_study(DEV_SEEDS if args.phase=='development' else FRESH_SEEDS)
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf8')
    print(json.dumps({'seeds':data['seeds'],'summary':data['summary']},sort_keys=True),flush=True)

if __name__=='__main__':main()
