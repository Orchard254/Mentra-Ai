"""V14 teacher-only experiment using actual MentraLM parameters and CPU SGD.

Target answers are never passed into features or checkpoint selection. The
experiment separates source-training cost, marginal target cost, and retention.
A fixed compact Boolean domain is NOT a general natural-language benchmark.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import random
import platform
import torch
from mentra.model import MentraLM
from mentra.neural_concept_bridge import (
    STATES, TARGETS, CFG, ConceptHead, native_tokens, feature_bank,
    source_accuracy, accuracy, digest_module, learn_source, train_head, task_features,
)

DEV_SEEDS = (31501, 31502, 31503)
FRESH_SEEDS = (31601, 31602, 31603, 31604, 31605)
ARMS = ('reuse_concept_channel', 'masked_concept_channel', 'scratch_random_backbone')


def split_states(seed):
    if seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    pool = list(STATES)
    random.Random(seed+781).shuffle(pool)
    source_train = tuple(pool[:48])
    source_test = tuple(pool[48:])
    target_test = tuple(pool[48:])
    # Same 24 input states for each skill; each skill has *new and distinct labels*
    # at the same input locations. No earlier target labels are rehearsed.
    tr = {name: tuple(pool[(j*8):(j*8)+24]) for j, name in enumerate(TARGETS)}
    # Targets use only states among pool[:40]; each target excludes evaluation.
    assert all(set(t).isdisjoint(target_test) for t in tr.values())
    return source_train, source_test, tr, target_test


def run_seed(seed, *, source_steps=80, target_steps=180, threads=2):
    if seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    if threads < 1:
        raise ValueError('INVALID_THREAD_COUNT')
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    src_train, src_test, train, test = split_states(seed)
    model = MentraLM(CFG)
    scratch = deepcopy(model)
    initial_fingerprint = digest_module(model)
    source_cost = learn_source(model, src_train, steps=source_steps, seed=seed)
    source_fingerprint = digest_module(model)
    source_holdout = source_accuracy(model, src_test)
    source_training = source_accuracy(model, src_train)
    scratch_fingerprint = digest_module(scratch)
    for p in scratch.parameters():
        p.requires_grad_(False)
    banks = {'reuse_concept_channel': feature_bank(model, expose_concept=True),
             'masked_concept_channel': feature_bank(model, expose_concept=False),
             'scratch_random_backbone': feature_bank(scratch, expose_concept=False)}
    by_skill = {arm: {skill: task_features(bank, skill) for skill in TARGETS}
                       for arm, bank in banks.items()}
    heads = {arm:{} for arm in ARMS}
    snapshots = {arm:{} for arm in ARMS}
    retention_integrity = []
    records = []
    costs = []
    for stage, name in enumerate(TARGETS):
        # Crucial: identical initial adapter parameters per arm per target.
        torch.manual_seed(seed + stage * 100 + 1)
        initial = ConceptHead()
        starting = deepcopy(initial.state_dict())
        for arm in ARMS:
            h = ConceptHead()
            h.load_state_dict(starting)
            history = train_head(h, by_skill[arm][name], train[name], name,
                                 steps=target_steps, seed=seed + stage)
            heads[arm][name] = h
            snapshots[arm][name] = digest_module(h)
            costs.append({'stage':stage+1,'skill':name,'arm':arm, **history})
        for arm in ARMS:
            # Re-evaluate EVERY previous skill after learning the new one.
            for skill in TARGETS[:stage+1]:
                correct, evaluated = accuracy(heads[arm][skill], by_skill[arm][skill], test, skill)
                retention_integrity.append(digest_module(heads[arm][skill]) == snapshots[arm][skill])
                records.append({'stage':stage+1,'new_skill':name,'skill_tested':skill,
                                'arm':arm,'correct':correct,'evaluated':evaluated})
    # Naive single shared head: training later skills updates all shared params.
    torch.manual_seed(seed+1)
    shared = ConceptHead()
    shared_records=[]
    for stage, name in enumerate(TARGETS):
        train_head(shared,by_skill['reuse_concept_channel'][name],train[name],name,
                   steps=target_steps,seed=seed+stage)
        for skill in TARGETS[:stage+1]:
            correct, evaluated = accuracy(shared,by_skill['reuse_concept_channel'][skill],test,skill)
            shared_records.append({'stage':stage+1,'new_skill':name,'skill_tested':skill,
                                   'correct':correct,'evaluated':evaluated})
    # All previous source and target heads remain byte-identical after later stages.
    # Demonstrates structural isolation, *not* plastic shared-weight retention.
    return {'seed':seed,'model_config':asdict(CFG),'torch_version':torch.__version__,
            'native_model_parameters':model.parameter_count(),
            'random_backbone_matches_pre_source':scratch_fingerprint==initial_fingerprint,
            'source_pretrained_weights_changed':source_fingerprint!=initial_fingerprint,
            'source_weights_remain_frozen':source_fingerprint==digest_module(model),
            'all_previous_adapter_digests_preserved': all(retention_integrity),
            'explicit_task_identifiers_in_all_arms':True,
            'source_accuracy_train':list(source_training),'source_accuracy_heldout':list(source_holdout),
            'source_cost':source_cost,
            'target_unique_labeled_states_per_skill':{name:len(train[name]) for name in TARGETS},
            'heldout_states_per_skill':len(test),
            'source_train_and_heldout_disjoint':not bool(set(src_train)&set(src_test)),
            'all_target_training_heldout_disjoint':all(not bool(set(t)&set(test)) for t in train.values()),
            'old_target_example_labels_replayed':0,
            'adapters_trainable_parameters_each':sum(p.numel() for p in ConceptHead().parameters()),
            'adapter_training_costs':costs,'isolated_results':records,
            'naive_shared_head_results':shared_records,
            'interpretation':'Structured frozen-core adapters: no weight update to previous tasks; capacity grows linearly with skills.'}


def run_study(seeds):
    trial=[run_seed(seed) for seed in seeds]
    summary={}
    for arm in ARMS:
        summary[arm]={name:{'correct':sum(next(r['correct'] for r in t['isolated_results']
                                           if r['arm']==arm and r['new_skill']==TARGETS[-1]
                                           and r['skill_tested']==name) for t in trial),
                            'evaluated':16*len(trial)} for name in TARGETS}
    summary['shared_naive']={name:{'correct':sum(next(r['correct'] for r in t['naive_shared_head_results']
                                            if r['new_skill']==TARGETS[-1] and r['skill_tested']==name)
                                             for t in trial), 'evaluated':16*len(trial)} for name in TARGETS}
    summary['source_heldout']={'correct':sum(t['source_accuracy_heldout'][0] for t in trial),
                               'evaluated':16*len(trial)}
    return {'study':'MENTRA_V14_NATIVE_NEURAL_CONCEPT_BRIDGE','seeds':list(seeds),
            'arms':list(ARMS),'skills':list(TARGETS),'summary':summary,'records':trial,
            'machine':{'python':platform.python_version(),'torch':torch.__version__,
                       'cpu_threads':torch.get_num_threads()}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',required=True,choices=('development','fresh'))
    p.add_argument('--output',required=True)
    args=p.parse_args()
    data=run_study(DEV_SEEDS if args.phase=='development' else FRESH_SEEDS)
    output=Path(args.output);output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(json.dumps(data['summary'],sort_keys=True),flush=True)

if __name__=='__main__':main()
