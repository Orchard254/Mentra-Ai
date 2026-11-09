"""Teacher-only V17 finite-capacity neural operator reuse study.

The fixed task operand bit, three-family candidate curriculum, 6-bit state
space and source OR teacher are engineered. Heldout labels are used ONLY after
training all stages; no prior-task labels enter subsequent optimizers.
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
from .neural_concept_bridge import CFG,learn_source,source_accuracy,feature_bank,digest_module
from .neural_capacity_reuse import (TASKS,FAMILIES,EXTRA_TASK,MAX_STEPS,BATCH,
    FixedNeuralHead,NeuralFamilyPool,correct,train_fixed)

DEV_SEEDS=(35101,35102,35103)
FRESH_SEEDS=(35201,35202,35203,35204,35205)
ARMS=('naive','partition7','partition5','family_pool','random_source_pool')
SOURCE_STEPS=80


def partitions(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    states=list(range(64))
    random.Random(seed+907).shuffle(states)
    src=tuple(states[:48]);held=tuple(states[48:])
    tasks={}
    for i,t in enumerate(TASKS+(EXTRA_TASK,)):
        # Every task gets a different ordered subset of 24 source-room states.
        start=(i*5)%24
        ids=tuple(src[start:start+24]);assert len(ids)==24
        tasks[t]={'train':ids[:20],'validation':ids[20:]}
    return src,held,tasks


def checksum(bank):return sha256(bank.numpy().tobytes()).hexdigest()


def run_seed(seed,cap=MAX_STEPS):
    torch.set_num_threads(2);torch.manual_seed(seed)
    src,held,parts=partitions(seed)
    native=MentraLM(CFG)
    random_native=deepcopy(native)
    random_native.eval()
    for p in random_native.parameters():p.requires_grad_(False)
    baseline_hash=digest_module(random_native)
    random_bank=feature_bank(random_native,expose_concept=True)
    source_cost=learn_source(native,src,steps=SOURCE_STEPS,seed=seed)
    source_hash=digest_module(native)
    trained_bank=feature_bank(native,expose_concept=True)
    trained_hash=checksum(trained_bank)
    source_eval=source_accuracy(native,held)

    torch.manual_seed(seed+17)
    initial=FixedNeuralHead('naive')
    neural={a:FixedNeuralHead(a) for a in ('naive','partition7','partition5')}
    for m in neural.values():m.net.load_state_dict(initial.net.state_dict())
    pool=NeuralFamilyPool();pool_random=NeuralFamilyPool()
    pools={'family_pool':pool,'random_source_pool':pool_random}
    records={a:[] for a in ARMS};stage_states={a:[] for a in neural}
    for j,task in enumerate(TASKS):
        train=parts[task]['train'];validation=parts[task]['validation']
        for arm,m in neural.items():
            c=train_fixed(m,trained_bank,train,validation,task,seed+j,cap=cap)
            records[arm].append({'task':task,'stage':j+1,**c})
            stage_states[arm].append(deepcopy(m.state_dict()))
        for arm,p in pools.items():
            bank=random_bank if arm=='random_source_pool' else trained_bank
            c=p.acquire(bank,train,validation,task,seed+j,cap=cap)
            records[arm].append({'stage':j+1,**c})
    # Unsupported fourth family: fixed cap 3 must refuse without inventing a rule.
    extra={a:p.acquire(random_bank if a=='random_source_pool' else trained_bank,
                 parts[EXTRA_TASK]['train'],parts[EXTRA_TASK]['validation'],EXTRA_TASK,
                 seed+7,cap=cap) for a,p in pools.items()}

    # All heldout evaluations are post-training, never checkpoint selection.
    score_grid={}
    for arm,m in neural.items():
        score_grid[arm]=[]
        for j,sd in enumerate(stage_states[arm]):
            probe=FixedNeuralHead(arm);probe.load_state_dict(sd)
            for task in TASKS[:j+1]:
                s=correct(probe,trained_bank,held,task)
                score_grid[arm].append({'stage':j+1,'task':task,'correct':s[0],'covered':s[1]})
    for arm,p in pools.items():
        bank=random_bank if arm=='random_source_pool' else trained_bank
        score_grid[arm]=[]
        for j,task in enumerate(TASKS,1):
            s=p.score(bank,held,task)
            score_grid[arm].append({'stage':j,'task':task,'correct':s[0],'covered':s[1]})

    final={};acquisition={};all_steps={};costs={};total_correct={}
    for arm in ARMS:
        grid=score_grid[arm]
        final[arm]={t:next((r['correct'] for r in grid if r['task']==t and (r['stage']==7 if arm in neural else True)),0) for t in TASKS}
        if arm=='partition5':
            final[arm][TASKS[5]]=0;final[arm][TASKS[6]]=0
        acquisition[arm]={t:next((r['correct'] for r in grid if r['task']==t and r['stage']==i),0) for i,t in enumerate(TASKS,1)}
        costs[arm]={'steps':sum(c['optimizer_steps'] for c in records[arm]),
                    'training_presentations':sum(c['label_presentations'] for c in records[arm]),
                    'stage_steps':[c['optimizer_steps'] for c in records[arm]],
                    'masteries':sum(int(c['mastered_train_validation']) for c in records[arm]),
                    'retained_parameter_slots':sum(p.numel() for p in neural[arm].parameters()) if arm in neural else pools[arm].report()['expert_parameter_slots'],
                    'task_label_checks':7*24 if arm in neural else pools[arm].supervised_checks}
        total_correct[arm]=sum(final[arm].values())
    # Reuse trainer cannot use prior data by construction. Check immutable ancestors.
    assert source_hash==digest_module(native)
    assert trained_hash==checksum(trained_bank)
    assert baseline_hash==digest_module(random_native)
    assert pool.stable() and pool_random.stable()
    assert all(not set(v['train']+v['validation'])&set(held) for v in parts.values())
    return {'seed':seed,'source_cost':source_cost,'source_heldout_correct':source_eval[0],
            'source_heldout_total':source_eval[1],
            'source_fingerprint_unchanged':True,'random_backbone_unchanged':True,
            'old_task_label_rows_replayed':0,'supervised_source_label_presentations':SOURCE_STEPS*32,
            'costs':costs,'records':records,'acquisition':acquisition,
            'final':final,'final_totals':total_correct,
            'heldout_size':len(held),'posthoc_heldout_grid':score_grid,
            'pool_report':pool.report(),'random_pool_report':pool_random.report(),
            'unsupported_eighth_family':extra,'neural_trainable_slots':sum(p.numel() for p in initial.parameters())}


def summarize(rows):
    result={}
    for arm in ARMS:
        total_covered=0
        for r in rows:
            for i,task in enumerate(TASKS):
                if arm=='partition5' and i>=5:
                    continue
                if arm in ('family_pool','random_source_pool'):
                    if r['records'][arm][i]['status'] not in ('NEW_FROZEN_EXPERT','REUSED_FROZEN_EXPERT'):
                        continue
                total_covered+=16
        result[arm]={
            'correct':sum(r['final_totals'][arm] for r in rows),
            'covered':total_covered,
            'possible':len(rows)*len(TASKS)*16,
            'target_steps':sum(r['costs'][arm]['steps'] for r in rows),
            'target_presentations':sum(r['costs'][arm]['training_presentations'] for r in rows),
            'masteries':sum(r['costs'][arm]['masteries'] for r in rows),
            'by_skill_correct':[sum(r['final'][arm][skill] for r in rows) for skill in TASKS],
            'by_skill_steps':[sum(r['costs'][arm]['stage_steps'][i] for r in rows) for i in range(7)],
        }
    return result


def run_study(seeds,cap=MAX_STEPS):
    records=[run_seed(s,cap=cap) for s in seeds]
    return {'study':'MENTRA_V17_FIXED_CAPACITY_NEURAL_OPERATOR_REUSE',
            'seeds':list(seeds),'tasks':list(TASKS),'families':list(FAMILIES),
            'arms':list(ARMS),'source_training_steps':SOURCE_STEPS,
            'source_training_batch':32,'target_cap_per_skill':cap,'target_batch':BATCH,
            'summary':summarize(records),'records':records,
            'environment':{'python':platform.python_version(),'torch':torch.__version__,
                           'threads':torch.get_num_threads()}}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=('development','fresh'),required=True)
    parser.add_argument('--output',required=True)
    a=parser.parse_args()
    data=run_study(DEV_SEEDS if a.phase=='development' else FRESH_SEEDS)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(json.dumps(data['summary'],sort_keys=True),flush=True)

if __name__=='__main__':main()
