"""Teacher-only V18: separate counterexample-seeking certification from neural training.

All source/student embeddings come from the genuine gradient-trained native
MentraLM. Current task audit labels are requested after learner picks states.
Heldout states/labels are unavailable until every stage and route is frozen.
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
from .neural_concept_bridge import CFG, learn_source, source_accuracy, feature_bank, digest_module
from .neural_capacity_reuse import TASKS, EXTRA_TASK, BATCH, MAX_STEPS, NeuralFamilyPool, expected
from .neural_witness_certification import WitnessCertifiedPool, GOOD

DEV_SEEDS=(37101,37102,37103)
FRESH_SEEDS=(37201,37202,37203,37204,37205)
ARMS=('v17_unchecked','v18_cell_witnesses','v18_random_witnesses')
SOURCE_STEPS=80


def partitions(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    states=list(range(64))
    random.Random(seed+907).shuffle(states)
    src=tuple(states[:48]); held=tuple(states[48:])
    tasks={}
    for i,task in enumerate((*TASKS,EXTRA_TASK)):
        start=(i*5)%24
        ids=tuple(src[start:start+24]); assert len(ids)==24
        tasks[task]={'train':ids[:20],'validation':ids[20:],
                     'witness_candidates':tuple(s for s in src if s not in ids)}
    return src,held,tasks


def label_provider(states,task):
    # Only teacher/evaluator uses this function. Learner requests selected
    # indices first and cannot inspect labels while deciding which to query.
    return tuple(int(x) for x in expected(torch.tensor(states,dtype=torch.long),task))


def run_seed(seed,cap=MAX_STEPS):
    if cap<1:raise ValueError('INVALID_TRAIN_CAP')
    torch.set_num_threads(2);torch.manual_seed(seed)
    source_states,held,parts=partitions(seed)
    native=MentraLM(CFG)
    source_cost=learn_source(native,source_states,steps=SOURCE_STEPS,seed=seed)
    source_hash=digest_module(native)
    bank=feature_bank(native,expose_concept=True)
    bank_hash=sha256(bank.numpy().tobytes()).hexdigest()
    source_held=source_accuracy(native,held)
    pools={'v17_unchecked':NeuralFamilyPool(),
           'v18_cell_witnesses':WitnessCertifiedPool(policy='cells'),
           'v18_random_witnesses':WitnessCertifiedPool(policy='random')}
    ledger={a:[] for a in ARMS}
    for i,task in enumerate(TASKS):
        row=parts[task]
        for arm,pool in pools.items():
            if arm=='v17_unchecked':
                r=pool.acquire(bank,row['train'],row['validation'],task,seed+i,cap=cap)
            else:
                r=pool.acquire_checked(bank,row['train'],row['validation'],
                    row['witness_candidates'],label_provider,task,seed+i,cap=cap)
            ledger[arm].append(r)
    trap={}
    for arm,pool in pools.items():
        row=parts[EXTRA_TASK]
        if arm=='v17_unchecked':
            r=pool.acquire(bank,row['train'],row['validation'],EXTRA_TASK,seed+7,cap=cap)
        else:
            r=pool.acquire_checked(bank,row['train'],row['validation'],
                row['witness_candidates'],label_provider,EXTRA_TASK,seed+7,cap=cap)
        trap[arm]=r
    # Evaluator scores heldout only AFTER the eighth task has been processed.
    scores={}
    for arm,pool in pools.items():
        by_skill=[]
        for task in TASKS:
            right,covered=pool.score(bank,held,task)
            by_skill.append({'task':task,'correct':right,'covered':covered})
        check=pool.score(bank,held,EXTRA_TASK)
        statuses=tuple(ledger[arm]);nsteps=sum(r['optimizer_steps'] for r in statuses)
        wlabels=pool.witness_queries if isinstance(pool,WitnessCertifiedPool) else 0
        scores[arm]={
            'by_skill':by_skill,
            'correct':sum(r['correct'] for r in by_skill),
            'covered':sum(r['covered'] for r in by_skill),
            'possible':112,
            'full_skill_masteries':sum(x['correct']==16 and x['covered']==16 for x in by_skill),
            'target_optimizer_steps':nsteps,
            'target_label_presentations':nsteps*BATCH,
            'current_task_label_checks':7*24,
            'witness_label_requests_including_eighth':wlabels,
            'unique_task_label_uses_including_eighth':8*24+wlabels,
            'expert_count':len(pool.experts),
            'expert_slots':sum(sum(p.numel() for p in e.parameters()) for e in pool.experts),
            'frozen_fingerprints_unchanged':pool.stable(),
            'eighth_status':trap[arm]['status'],
            'eighth_correct':check[0],
            'eighth_covered':check[1],
            'eighth_false_certification':EXTRA_TASK in pool.routes and check[0]!=check[1],
            'certification_rejections':pool.rejected_routes if isinstance(pool,WitnessCertifiedPool) else 0,
            'history':statuses,
            'eighth_record':trap[arm],
        }
    if digest_module(native)!=source_hash or sha256(bank.numpy().tobytes()).hexdigest()!=bank_hash:
        raise RuntimeError('SOURCE_MUTATED')
    for arm,p in pools.items():
        if not p.stable():raise RuntimeError('EXPERT_MUTATED')
        if not all(set(parts[t]['witness_candidates']).isdisjoint(held) for t in (*TASKS,EXTRA_TASK)):
            raise RuntimeError('WITNESS_HELDOUT_OVERLAP')
    return {'seed':seed,'source_heldout_correct':source_held[0],
            'source_heldout_total':source_held[1],
            'source_optimizer_steps':SOURCE_STEPS,'source_label_presentations':SOURCE_STEPS*32,
            'source_trainable_parameters':source_cost['source_trainable_parameters'],
            'source_unchanged':True,'old_task_label_rows_replayed':0,
            'task_scores':scores,'heldout_size':len(held)}


def summarize(records):
    summary={}
    for arm in ARMS:
        rows=[r['task_scores'][arm] for r in records]
        summary[arm]={
            'correct':sum(x['correct'] for x in rows),
            'covered':sum(x['covered'] for x in rows),
            'possible':sum(x['possible'] for x in rows),
            'full_seven_mastery_seeds':sum(x['full_skill_masteries']==7 for x in rows),
            'target_steps':sum(x['target_optimizer_steps'] for x in rows),
            'target_presentations':sum(x['target_label_presentations'] for x in rows),
            'new_witness_labels':sum(x['witness_label_requests_including_eighth'] for x in rows),
            'false_eighth_certifications':sum(x['eighth_false_certification'] for x in rows),
            'eighth_certified':sum(x['eighth_covered']>0 for x in rows),
            'certification_rejections':sum(x['certification_rejections'] for x in rows),
            'correct_by_skill':[sum(x['by_skill'][i]['correct'] for x in rows) for i in range(7)],
            'covered_by_skill':[sum(x['by_skill'][i]['covered'] for x in rows) for i in range(7)],
        }
    return summary


def run_study(seeds,cap=MAX_STEPS):
    r=[run_seed(s,cap=cap) for s in seeds]
    return {'study':'MENTRA_V18_NEURAL_WITNESS_CERTIFICATION',
            'seeds':list(seeds),'skills':list(TASKS),'extra_skill':EXTRA_TASK,
            'arms':list(ARMS),'source_steps':SOURCE_STEPS,'target_cap':cap,
            'target_batch':BATCH,'summary':summarize(r),'records':r,
            'environment':{'python':platform.python_version(),
                           'torch':torch.__version__,'threads':torch.get_num_threads()}}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',required=True,
                 choices=('development','fresh'));parser.add_argument('--output',required=True)
    a=parser.parse_args();data=run_study(DEV_SEEDS if a.phase=='development' else FRESH_SEEDS)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(json.dumps(data['summary'],sort_keys=True),flush=True)

if __name__=='__main__':main()
