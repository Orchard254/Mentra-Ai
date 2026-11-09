"""V15 native MentraLM five-skill, 3-family continual learning comparison.

Teacher-only labels and evaluation are isolated. All shared arms receive the
same inputs, initial head, number of optimizer updates, and batch indices.
Old-task examples and labels are absent from every later task's optimizer loop.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
import platform
from pathlib import Path
import random
import torch
from .model import MentraLM
from .neural_concept_bridge import CFG, feature_bank, digest_module, learn_source, source_accuracy
from .shared_neural_retention import SKILLS, FAMILIES, SharedHead, Consolidation, evaluate, learn_skill, snapshot_hash

DEV_SEEDS=(32501,32502,32503)
FRESH_SEEDS=(32601,32602,32603,32604,32605)
ARMS=('naive_shared','consolidated_shared','frozen_per_skill')
SOURCE_STEPS=80
TARGET_STEPS=120
BATCH=16
EWC_STRENGTH=.05


def partitions(seed):
    if seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    states=list(range(64));random.Random(seed+781).shuffle(states)
    source_train=tuple(states[:48]);heldout=tuple(states[48:])
    target={skill:tuple(states[(j*5)%24:(j*5)%24+24]) for j,skill in enumerate(SKILLS)}
    # all skill inputs drawn from source_train, never heldout
    assert all(len(set(x)) == 24 and not set(x)&set(heldout) for x in target.values())
    return source_train,heldout,target


def run_seed(seed, *, target_steps=TARGET_STEPS, ewc_strength=EWC_STRENGTH):
    if seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    src_train,heldout,training=partitions(seed)
    native=MentraLM(CFG)
    source_cost=learn_source(native,src_train,steps=SOURCE_STEPS,seed=seed)
    frozen_sha=digest_module(native)
    heldout_source=source_accuracy(native,heldout)
    bank=feature_bank(native,expose_concept=True)
    torch.manual_seed(seed+17)
    initial=SharedHead().state_dict()
    models={arm:SharedHead() for arm in ('naive_shared','consolidated_shared')}
    for model in models.values():model.load_state_dict(initial)
    ewc=Consolidation(strength=ewc_strength)
    frozen_heads={}
    frozen_hashes={}
    records=[];costs=[]
    for index,skill in enumerate(SKILLS):
        for arm,head in models.items():
            reg=ewc if arm=='consolidated_shared' else None
            c=learn_skill(head,bank,training[skill],skill,steps=target_steps,seed=seed+index,batch=BATCH,consolidation=reg)
            costs.append({'arm':arm,'stage':index+1,'skill':skill,**c})
        torch.manual_seed(seed+17)  # identical initial task-independent head seed
        isolated=SharedHead();isolated.load_state_dict(initial)
        c=learn_skill(isolated,bank,training[skill],skill,steps=target_steps,seed=seed+index,batch=BATCH)
        frozen_heads[skill]=isolated
        frozen_hashes[skill]=snapshot_hash(isolated)
        costs.append({'arm':'frozen_per_skill','stage':index+1,'skill':skill,**c})
        for arm,head in [('naive_shared',models['naive_shared']),('consolidated_shared',models['consolidated_shared'])]:
            for prior in SKILLS[:index+1]:
                correct,total=evaluate(head,bank,heldout,prior)
                records.append({'arm':arm,'stage':index+1,'new_skill':skill,'tested_skill':prior,'correct':correct,'total':total})
        for prior in SKILLS[:index+1]:
            correct,total=evaluate(frozen_heads[prior],bank,heldout,prior)
            records.append({'arm':'frozen_per_skill','stage':index+1,'new_skill':skill,'tested_skill':prior,'correct':correct,'total':total})
        assert all(snapshot_hash(frozen_heads[s])==frozen_hashes[s] for s in frozen_heads)
    return {'seed':seed,'skills':list(SKILLS),'families':list(FAMILIES),
            'source_accuracy_heldout':[int(x) for x in heldout_source],
            'source_fingerprint_unchanged':digest_module(native)==frozen_sha,
            'source_cost':source_cost,'frozen_source_fingerprint':frozen_sha,
            'target_train_states_per_skill':{k:len(v) for k,v in training.items()},
            'heldout_count':len(heldout),'no_target_test_leak':not any(set(v)&set(heldout) for v in training.values()),
            'old_example_replay':0,'head_parameters':sum(p.numel() for p in SharedHead().parameters()),
            'frozen_per_skill_parameters':len(SKILLS)*sum(p.numel() for p in SharedHead().parameters()),
            'shared_consolidation_scalars':ewc.retained_scalars(),
            'consolidation_sensitivity_calls':ewc.sensitivity_forward_calls,
            'frozen_head_hashes_preserved':all(snapshot_hash(frozen_heads[s])==frozen_hashes[s] for s in frozen_heads),
            'records':records,'training_costs':costs}


def run_study(seeds):
    records=[run_seed(seed) for seed in seeds]
    final={arm:{skill:sum(next(rec['correct'] for rec in r['records'] if rec['arm']==arm and rec['stage']==5 and rec['tested_skill']==skill) for r in records)
                for skill in SKILLS} for arm in ARMS}
    forward={arm:{skill:sum(next(rec['correct'] for rec in r['records'] if rec['arm']==arm and rec['stage']==idx+1 and rec['tested_skill']==skill) for r in records)
                for idx,skill in enumerate(SKILLS)} for arm in ARMS}
    return {'study':'MENTRA_V15_NATIVE_SHARED_NEURAL_RETENTION',
            'seeds':list(seeds),'skills':list(SKILLS),'families':list(FAMILIES),'arms':list(ARMS),
            'source_correct':sum(r['source_accuracy_heldout'][0] for r in records),
            'summary':{'final':final,'at_acquisition':forward},'records':records,
            'training':{'source_steps':SOURCE_STEPS,'target_steps_per_skill':TARGET_STEPS,'batch':BATCH,'ewc_strength':EWC_STRENGTH},
            'environment':{'python':platform.python_version(),'torch':torch.__version__,'threads':torch.get_num_threads()}}


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('development','fresh'),required=True);p.add_argument('--output',required=True)
    a=p.parse_args();data=run_study(DEV_SEEDS if a.phase=='development' else FRESH_SEEDS)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'source_correct':data['source_correct'],'summary':data['summary']},sort_keys=True),flush=True)

if __name__=='__main__':main()
