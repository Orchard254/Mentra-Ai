"""V31 development: genuinely global withheld input coordinates across all skills.

This is exploratory, NOT fresh-seed confirmation. A 16-state global test block
is never used for source training, current task training or validation for any
of five tasks. Neural source, EWC, task definitions and architecture are V30.
"""
from __future__ import annotations
import json
import random
from pathlib import Path
from hashlib import sha256
from . import transfer_probe_v30 as v30

SEEDS=v30.GLOBAL_HOLDOUT_DEV_SEEDS
ARMS=('pretrained','raw_only','random_native','mislabelled_source','pretrained_hidden_only')
TRAIN_COUNTS=(16,24)

def global_partition(seed):
    if seed not in SEEDS:raise ValueError('INVALID_OR_PROTECTED_GLOBAL_HOLDOUT_SEED')
    states=list(range(64))
    random.Random(f'MENTRA_V31_GLOBAL_HOLDOUT|{seed}').shuffle(states)
    reserved=tuple(states[:16]);pool=tuple(states[16:])
    assert len(reserved)==16 and len(pool)==48 and not set(reserved)&set(pool)
    return reserved,pool

def source_subset(seed):
    heldout,pool=global_partition(seed)
    states=list(pool)
    random.Random(f'MENTRA_V31_SOURCE|{seed}').shuffle(states)
    return tuple(states[:24])

def skill_split(seed,task,n_train):
    if seed not in SEEDS or type(task) is not int or task not in range(5) or n_train not in TRAIN_COUNTS:
        raise ValueError('INVALID_V31_INPUT')
    heldout,pool=global_partition(seed)
    states=list(pool)
    random.Random(f'MENTRA_V31_SKILL|{seed}|{task}').shuffle(states)
    return {'train':tuple(states[:n_train]),'validation':tuple(states[24:32]),
            'test':heldout,'permutation_sha256':sha256(bytes(states)).hexdigest()}

def audit_global_holdout(seed):
    heldout,pool=global_partition(seed)
    observed=set(source_subset(seed))
    train_by_skill=[]
    for skill in range(5):
        part=skill_split(seed,skill,24)
        train_by_skill.append(set(part['train']))
        observed.update(part['train']);observed.update(part['validation'])
    return {'global_test_count':len(heldout),
            'source_training_count':len(source_subset(seed)),
            'heldout_observed_during_any_training_or_validation':len(set(heldout)&observed),
            'global_test_sha256':sha256(bytes(heldout)).hexdigest(),
            'cross_skill_input_overlap_allowed':any(train_by_skill[i]&train_by_skill[j]
                         for i in range(5) for j in range(i+1,5))}

def run_dev(seeds=SEEDS,arms=ARMS,budgets=TRAIN_COUNTS):
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in SEEDS for s in seeds):
        raise ValueError('PROTECTED_OR_DUPLICATE_SEEDS')
    records=[]
    for seed in seeds:
        audit=audit_global_holdout(seed)
        if audit['heldout_observed_during_any_training_or_validation']:
            raise AssertionError('GLOBAL_HOLDOUT_LEAKAGE')
        banks,source=v30.prepare_banks(seed,24,source_ids=source_subset(seed))
        records.append({'seed':seed,'global_holdout_audit':audit,'source':source})
        for n in budgets:
            for arm in arms:
                r=v30.run_arm(seed,arm,banks[arm],n,splitter=skill_split)
                r['global_holdout_sha256']=audit['global_test_sha256']
                records.append(r)
    summary={str(n):{arm:{
        'final':sum(r['final'] for r in records if r.get('arm')==arm and r['train_count']==n),
        'acquired':sum(r['acquired'] for r in records if r.get('arm')==arm and r['train_count']==n),
        'forgetting':sum(r['forgotten'] for r in records if r.get('arm')==arm and r['train_count']==n),
        'unique_target_teacher_labels':sum(r['unique_task_teacher_labels'] for r in records if r.get('arm')==arm and r['train_count']==n),
        } for arm in arms} for n in budgets}
    return {'phase':'development_only','global_unseen_across_all_skills':True,
            'native_source_training_states_per_seed':24,
            'seeds':list(seeds),'arm_names':list(arms),'budgets':list(budgets),
            'global_heldout_per_seed_skill':16,
            'records':records,'summary':summary,
            'limitations':['Synthetic teacher-defined five Boolean operations',
            'Native pretrained Transformer remains frozen',
            'Explicit task identity and all raw bit coordinates are supplied',
            'Only the global test states, not all cross-skill observations, are disjoint',
            'Development seeds; no prospective sealed evaluation']}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    data=run_dev()
    Path(args.out).write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'summary':data['summary'],'source_correct':[x['source']['source_correct_of_64'] for x in data['records'] if 'source' in x]},sort_keys=True))
