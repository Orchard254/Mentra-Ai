"""Teacher-only V16 CPU-only neural retention and marginal acquisition-cost study.

Holdout results are computed AFTER all training/early stopping; training controls
use only current task's training and 4-state validation (not old task labels).
Full native MentraLM is trained as a frozen source representation per seed.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import torch
from .model import MentraLM
from .neural_concept_bridge import CFG, feature_bank, digest_module, learn_source, source_accuracy
from .shared_neural_retention import SKILLS, FAMILIES, SharedHead, Consolidation
from .neural_adaptive_curriculum import (ARMS, GradientMask, PartitionedHead,
    CAP_STEPS, BATCH, CHECK_EVERY, accuracy, train_stage)

DEV_SEEDS=(33501,33502,33503)
FRESH_SEEDS=(33601,33602,33603,33604,33605)
PROTECTION_FRACTION=.20
EWC_STRENGTH=.05
SOURCE_STEPS=80


def partitions(seed):
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    states=list(range(64))
    random.Random(seed+781).shuffle(states)
    source=tuple(states[:48])
    test=tuple(states[48:])
    tasks={}
    for j, skill in enumerate(SKILLS):
        twentyfour=tuple(states[(j*5)%24:(j*5)%24+24])
        tasks[skill]={'train':twentyfour[:20], 'validation':twentyfour[20:]}
        assert len(set(twentyfour))==24 and not set(twentyfour)&set(test)
    return source, test, tasks


def digest_bank(bank):
    return sha256(bank.numpy().tobytes()).hexdigest()


def run_seed(seed, *, cap=CAP_STEPS, protected_fraction=PROTECTION_FRACTION):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    source_train, test, tasks=partitions(seed)
    native=MentraLM(CFG)
    # Matched initialization: scratch control never receives source updates.
    random_native=deepcopy(native).eval()
    for p in random_native.parameters():p.requires_grad_(False)
    random_bank=feature_bank(random_native,expose_concept=True)
    random_source_hash=digest_module(random_native)
    source_cost=learn_source(native, source_train, steps=SOURCE_STEPS, seed=seed)
    frozen_source=digest_module(native)
    src_eval=source_accuracy(native,test)
    bank=feature_bank(native,expose_concept=True)
    bank_digest=digest_bank(bank)
    torch.manual_seed(seed+17)
    initial=SharedHead()
    template=deepcopy(initial.state_dict())
    methods={k:SharedHead() for k in ARMS if k not in ('fixed_partition','random_backbone_partition')}
    methods['fixed_partition']=PartitionedHead()
    methods['random_backbone_partition']=PartitionedHead()
    for m in methods.values():
        m.net.load_state_dict(initial.net.state_dict())
    consolidation=Consolidation(strength=EWC_STRENGTH)
    protection=GradientMask(protected_fraction=protected_fraction)
    checkpoints={arm:{} for arm in ARMS}
    costs={arm:[] for arm in ARMS}
    metadata={}
    for stage,skill in enumerate(SKILLS,1):
        for arm in ARMS:
            reg=consolidation if arm=='consolidated_shared' else None
            protect=protection if arm=='gradient_mask' else None
            cost=train_stage(methods[arm],random_bank if arm=='random_backbone_partition' else bank,tasks[skill]['train'],tasks[skill]['validation'],skill,
                             arm=arm,seed=seed+stage-1,cap=cap,batch=BATCH,check_every=CHECK_EVERY,
                             consolidation=reg,gradient_mask=protect)
            costs[arm].append(cost)
            checkpoints[arm][stage]=deepcopy(methods[arm].state_dict())
        metadata[str(stage)]={'new_skill':skill}
    # Restrict all test measurements to this post-training section.
    measurements=[]
    for arm in ARMS:
        probe=PartitionedHead() if arm in ('fixed_partition','random_backbone_partition') else SharedHead()
        for stage,skill in enumerate(SKILLS,1):
            probe.load_state_dict(checkpoints[arm][stage])
            for prior in SKILLS[:stage]:
                correct,n=accuracy(probe,random_bank if arm=='random_backbone_partition' else bank,test,prior)
                measurements.append({'arm':arm,'after_skill':stage,'tested_skill':prior,
                                     'correct':correct,'total':n})
    assert frozen_source==digest_module(native) and bank_digest==digest_bank(bank)
    assert all(not set(tasks[s]['train'])&set(test) and not set(tasks[s]['validation'])&set(test)
               for s in SKILLS)
    final={arm:{skill:next(r['correct'] for r in measurements
                           if r['arm']==arm and r['after_skill']==5 and r['tested_skill']==skill)
                for skill in SKILLS} for arm in ARMS}
    acquisition={arm:{skill:next(r['correct'] for r in measurements
                                 if r['arm']==arm and r['after_skill']==idx+1 and r['tested_skill']==skill)
                      for idx,skill in enumerate(SKILLS)} for arm in ARMS}
    return {'seed':seed,'source_heldout_correct':src_eval[0], 'source_heldout_total':src_eval[1],
            'source_cost':source_cost,'source_fingerprint_unchanged':frozen_source==digest_module(native),
            'untrained_random_backbone_unchanged':digest_module(random_native)==random_source_hash,
            'no_old_training_labels_replayed':True,'old_examples_seen_by_later_optimizer':0,
            'source_train_unique_states':len(source_train),'source_frozen_parameters':native.parameter_count(),
            'head_parameter_slots':sum(p.numel() for p in SharedHead().parameters()),
            'gradient_mask_metadata_scalars':protection.retained_scalars(),
            'consolidation_metadata_scalars':consolidation.retained_scalars(),
            'gradient_mask_importance_probes':protection.probed_examples,
            'consolidation_importance_probes':consolidation.sensitivity_forward_calls,
            'acquisition':acquisition,'final':final,'costs':costs,'heldout_grid':measurements,
            'heldout_size':len(test),
            'train_validation_sizes':{s:{k:len(v) for k,v in parts.items()} for s,parts in tasks.items()},
            'task_families':dict(zip(SKILLS,FAMILIES))}


def aggregate(rows):
    summary={}
    for arm in ARMS:
        stages=[]
        for j, skill in enumerate(SKILLS):
            costs=[r['costs'][arm][j] for r in rows]
            stages.append({'skill':skill,'optimizer_steps':sum(c['optimizer_steps'] for c in costs),
                           'supervised_presentations':sum(c['supervised_presentations'] for c in costs),
                           'train_validation_masteries':sum(c['mastered_train_validation'] for c in costs),
                           'heldout_at_acquisition_correct':sum(r['acquisition'][arm][skill] for r in rows),
                           'heldout_at_final_correct':sum(r['final'][arm][skill] for r in rows)})
        summary[arm]={
            'final_correct':sum(sum(r['final'][arm].values()) for r in rows),
            'final_possible':len(rows)*len(SKILLS)*16,
            'initial_acquisition_correct':sum(sum(r['acquisition'][arm].values()) for r in rows),
            'optimizer_steps_total':sum(s['optimizer_steps'] for s in stages),
            'supervised_presentations_total':sum(s['supervised_presentations'] for s in stages),
            'train_validation_masteries':sum(s['train_validation_masteries'] for s in stages),
            'stage_costs':stages}
    return summary


def run_study(seeds,*,cap=CAP_STEPS,protected_fraction=PROTECTION_FRACTION):
    records=[run_seed(s,cap=cap,protected_fraction=protected_fraction) for s in seeds]
    return {'study':'MENTRA_V16_ADAPTIVE_NATIVE_NEURAL_RETENTION','seeds':list(seeds),
            'skills':list(SKILLS),'families':list(FAMILIES),'arms':list(ARMS),
            'source_correct':sum(r['source_heldout_correct'] for r in records),
            'fixed_budget':{'source_optimizer_steps':SOURCE_STEPS,'source_batch':32,
                            'target_cap_per_skill':cap,'target_batch':BATCH,
                            'validation_every':CHECK_EVERY,'mastery_streak':2,
                            'ewc_strength':EWC_STRENGTH,'gradient_mask_fraction':protected_fraction},
            'summary':aggregate(records), 'records':records,
            'environment':{'python':platform.python_version(),'torch':torch.__version__,
                           'threads':torch.get_num_threads()}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=('development','fresh'),required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    result=run_study(DEV_SEEDS if a.phase=='development' else FRESH_SEEDS)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'source_correct':result['source_correct'],'summary':result['summary']},sort_keys=True),flush=True)

if __name__=='__main__':main()
