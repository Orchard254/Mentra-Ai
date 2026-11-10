"""V29 exploratory CPU probe: causal reuse controls and weighted trust-region retention.

Five routed Boolean skills and native-source feature construction match V28, but
V29 has its own development seeds. The native Transformer remains frozen once
pretrained. Shared 1,024-parameter torso and current routed readout can change;
completed readouts are frozen. Prior labeled examples are never rehearsed.

All 64 *unlabeled* states are encoded for the feature bank; explicit task IDs,
raw bits, and teacher-given source OR are privileges, not autonomous discovery.
Do not claim general intelligence or sealed-seed confirmation from this probe.
"""
from __future__ import annotations
import argparse
import json
import random
import resource
import time
from hashlib import sha256
from pathlib import Path
import torch
from torch.nn import functional as F
from . import neural_continual as v28
from .neural_concept_bridge import (CFG, STATES, MentraLM, digest_module,
                                    feature_bank, learn_source, source_accuracy)

DEV_SEEDS=(54501,54502,54503)
RESERVED_SEEDS=(54601,54602,54603,54604,54605)  # NOT enabled in this code
ARMS=('pretrained_naive','pretrained_ewc','pretrained_trust','pretrained_adaptive',
      'scratch_ewc','reuse_disabled_ewc','pretrained_frozen')
STEPS=220;BATCH=16;LR=.025;IMPORTANCE=120.0
TRUST_RMS_LIMIT=.02
STREAK_REQUIRED=3
CHECK_EVERY=10
SOURCE_STEPS=80


def task_split(seed:int, skill:int):
    if type(seed) is not int or seed not in DEV_SEEDS or type(skill) is not int or skill not in range(5):
        raise ValueError('UNREGISTERED_DEVELOPMENT_SEED_OR_TASK')
    xs=list(STATES)
    random.Random(f'MENTRA_V29_SPLIT|{seed}|{skill}').shuffle(xs)
    return {'train':tuple(xs[:40]),'val':tuple(xs[40:48]),'test':tuple(xs[48:]),
            'permutation_sha256':sha256(bytes(xs)).hexdigest()}


def bank_for_seed(seed:int):
    if seed not in DEV_SEEDS:raise ValueError('NO_FRESH_SEED_ACCESS')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    states=list(STATES);random.Random(seed+701).shuffle(states)
    source=MentraLM(CFG)
    # Freeze a copy of random initial source for true zero-source-training control.
    raw_bank=feature_bank(source,expose_concept=True)
    init_sha=digest_module(source)
    t=time.process_time()
    source_info=learn_source(source,states[:48],steps=SOURCE_STEPS,seed=seed)
    source_seconds=time.process_time()-t
    trained_bank=feature_bank(source,expose_concept=True)
    trained_sha=digest_module(source)
    if trained_bank.shape!=(64,31):raise AssertionError('BAD_NATIVE_FEATURE_BANK')
    disabled=trained_bank.clone();disabled[:,:25]=0.0;disabled[:,24]=0.5
    return {'pretrained':trained_bank,'scratch':raw_bank,'disabled':disabled}, {
        'source_correct_of_64':source_accuracy(source,STATES)[0],
        'source_random_initial_sha256':init_sha,
        'source_final_sha256':trained_sha,
        'source_frozen_sha256':digest_module(source),
        'source_cost':source_info,'source_cpu_seconds':source_seconds,
        'feature_bank_floats_per_arm':trained_bank.numel(),
        'source_frozen_after_learning':not any(p.requires_grad for p in source.parameters()),
    }


@torch.no_grad()
def evaluate(model,bank,skill,states):
    ids=torch.tensor(tuple(states),dtype=torch.long)
    predictions=model(bank[ids],skill).argmax(-1)
    return int((predictions==v28.target(ids,skill)).sum())


def flat_shared(model):
    return torch.cat([p.detach().flatten() for p in model.shared.parameters()])


def load_shared(model,vector):
    with torch.no_grad():
        i=0
        for p in model.shared.parameters():
            n=p.numel();p.copy_(vector[i:i+n].reshape_as(p));i+=n
    assert i==vector.numel()


def weighted_drift(params, importance, weighted_targets):
    anchor=weighted_targets/importance.clamp_min(1e-8)
    return (importance*(params-anchor).square()).sum()


def bound_step(model,importance,weighted_targets,limit):
    """Project AdamW-proposed shared parameters into OLD importance ellipsoid.

    Applies only to SHARED parameters after skill 1; current readout remains
    plastic. Anchors/importance are sufficient-statistic arrays, not examples.
    """
    if not bool(importance.any()):return False
    flat=flat_shared(model)
    drift=weighted_drift(flat,importance,weighted_targets)
    radius_sq=(limit**2)*importance.sum()
    if float(drift)<=float(radius_sq):return False
    center=weighted_targets/importance.clamp_min(1e-8)
    factor=(radius_sq/drift.clamp_min(1e-12)).sqrt()
    projected=torch.where(importance>1e-10,center+(flat-center)*factor,flat)
    load_shared(model,projected)
    return True


def run_arm(seed:int, arm:str, bank:torch.Tensor):
    if seed not in DEV_SEEDS or arm not in ARMS or bank.shape!=(64,31):
        raise ValueError('BAD_V29_ARM_OR_INPUT')
    torch.manual_seed(seed+909)
    model=v28.RoutedMultiHead()
    shared=tuple(model.shared.parameters());shared_count=model.shared_parameter_count()
    importance=torch.zeros(shared_count);weighted_targets=torch.zeros(shared_count)
    saved_readout_hashes=[];stages=[];projection_events=0
    for skill in range(5):
        part=task_split(seed,skill)
        s=torch.tensor(part['train'],dtype=torch.long)
        x=bank[s];y=v28.target(s,skill)  # current skill ONLY in optimizer context
        rng=torch.Generator().manual_seed(seed*100+skill)
        learn_shared=list(shared) if (arm!='pretrained_frozen' or skill==0) else []
        optimizer=torch.optim.AdamW([*learn_shared,*model.readouts[skill].parameters()],lr=LR,weight_decay=0.0)
        before=flat_shared(model)
        t0=time.process_time();mastery=None;streak=0;steps_used=0;checks=0;max_weighted_rms=0.0
        proj_here=0
        for step in range(1,STEPS+1):
            ix=torch.randint(len(s),(BATCH,),generator=rng)
            loss=F.cross_entropy(model(x[ix],skill),y[ix])
            if skill>0 and arm in ('pretrained_ewc','pretrained_trust','pretrained_adaptive','scratch_ewc','reuse_disabled_ewc'):
                weight=torch.cat([p.flatten() for p in shared])
                loss=loss+IMPORTANCE*weighted_drift(weight,importance,weighted_targets)
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            if skill>0 and bool(importance.any()):
                weighted=weighted_drift(flat_shared(model),importance,weighted_targets)
                max_weighted_rms=max(max_weighted_rms,float((weighted/importance.sum().clamp_min(1e-12)).sqrt()))
            if arm=='pretrained_trust' and skill>0:
                event=bound_step(model,importance,weighted_targets,TRUST_RMS_LIMIT)
                proj_here+=int(event)
            steps_used=step
            if step%CHECK_EVERY==0:
                checks+=1
                v=evaluate(model,bank,skill,part['val'])
                streak=streak+1 if v==8 and evaluate(model,bank,skill,part['train'])>=39 else 0
                if mastery is None and streak>=STREAK_REQUIRED:mastery=step
                if arm=='pretrained_adaptive' and mastery is not None:
                    break
        train_seconds=time.process_time()-t0
        if arm in ('pretrained_ewc','pretrained_trust','pretrained_adaptive','scratch_ewc','reuse_disabled_ewc'):
            observed=bank[torch.tensor(part['train'][:8],dtype=torch.long)]
            jac=v28.routed_jacobians(model,observed,skill)
            fisher=jac.square().mean(1)
            importance+=fisher
            weighted_targets+=fisher*flat_shared(model)
        unchanged=all(digest_module(model.readouts[i])==h for i,h in enumerate(saved_readout_hashes))
        for p in model.readouts[skill].parameters():p.requires_grad_(False)
        saved_readout_hashes.append(digest_module(model.readouts[skill]))
        delta=float(torch.linalg.vector_norm(flat_shared(model)-before))
        projection_events+=proj_here
        tested=[]
        for old in range(skill+1):
            prior=task_split(seed,old)
            tested.append({'skill':v28.SKILLS[old],
                           'test_correct':evaluate(model,bank,old,prior['test']),
                           'train_correct':evaluate(model,bank,old,prior['train']),
                           'test_total':16})
        stages.append({'skill':v28.SKILLS[skill], 'train_correct':evaluate(model,bank,skill,part['train']),
                       'validation_correct':evaluate(model,bank,skill,part['val']),
                       'first_mastery_step':mastery,'optimizer_steps':steps_used,
                       'current_label_presentations':steps_used*BATCH,
                       'unique_current_teacher_labels':40,
                       'validation_label_checks':checks*8,
                       'shared_parameter_movement_l2':delta,
                       'trust_projection_events':proj_here,'maximum_weighted_rms_before_projection':max_weighted_rms,
                       'training_cpu_seconds':train_seconds,
                       'prior_readouts_unchanged':unchanged,
                       'per_skill':tested,
                       'split_sha256':part['permutation_sha256'],
                       'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    acquired=sum(st['per_skill'][-1]['test_correct'] for st in stages)
    final=sum(s['test_correct'] for s in stages[-1]['per_skill'])
    return {'arm':arm,'seed':seed,'shared_torso_parameters':shared_count,
            'readout_parameters':model.per_task_parameter_count(),
            'persistent_model_params':sum(p.numel() for p in model.parameters()),
            'extra_consolidation_floats':2*shared_count if bool(importance.any()) else 0,
            'feature_bank_floats':bank.numel(),
            'training_source_teacher_labels_added_by_this_arm':0,
            'rehearsed_prior_labeled_examples':0,
            'projection_events':projection_events,
            'old_readouts_unchanged':all(st['prior_readouts_unchanged'] for st in stages),
            'total_steps':sum(st['optimizer_steps'] for st in stages),
            'total_current_label_presentations':sum(st['current_label_presentations'] for st in stages),
            'total_current_unique_teacher_labels':sum(st['unique_current_teacher_labels'] for st in stages),
            'heldout_label_reads':sum(16*(i+1) for i in range(5)),
            'validation_label_checks':sum(st['validation_label_checks'] for st in stages),
            'total_training_cpu_seconds':sum(st['training_cpu_seconds'] for st in stages),
            'acquired_correct_of_80':acquired,'final_correct_of_80':final,
            'net_forgotten':acquired-final,
            'stages':stages}



def retention_audit(arm_result:dict, *, max_cell_drop=1, max_net_drop=2):
    """Audit heldout forgetting; distinct from ability to acquire new tasks."""
    stages=arm_result['stages']
    if len(stages)!=5 or any(len(s['per_skill'])!=i+1 for i,s in enumerate(stages)):
        raise ValueError('INCOMPLETE_FIVE_SKILL_CHAIN')
    initial=[s['per_skill'][-1]['test_correct'] for s in stages]
    final=[s['test_correct'] for s in stages[-1]['per_skill']]
    losses=[max(0,a-b) for a,b in zip(initial,final)]
    net=sum(initial)-sum(final)
    return {'losses_by_skill':losses,'net_forgotten':net,
            'strict_retention_pass':max(losses)<=max_cell_drop and net<=max_net_drop,
            'frozen_old_readouts_pass':all(s['prior_readouts_unchanged'] for s in stages)}

def run_seed(seed:int, *, arms=ARMS):
    banks,source=bank_for_seed(seed)
    results=[]
    for arm in arms:
        b=banks['scratch'] if arm=='scratch_ewc' else banks['disabled'] if arm=='reuse_disabled_ewc' else banks['pretrained']
        results.append(run_arm(seed,arm,b))
    return {'seed':seed,'native_source':source,'arms':results}


def run_development(seeds=DEV_SEEDS, *, arms=ARMS):
    if not seeds or any(s not in DEV_SEEDS for s in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError('PROTECTED_EVALUATION_SEEDS_NOT_PERMITTED')
    started=time.process_time()
    runs=[run_seed(s,arms=arms) for s in seeds]
    summary={a:{'final_correct':sum(next(r for r in x['arms'] if r['arm']==a)['final_correct_of_80'] for x in runs),
                'acquired_correct':sum(next(r for r in x['arms'] if r['arm']==a)['acquired_correct_of_80'] for x in runs),
                'net_forgotten':sum(next(r for r in x['arms'] if r['arm']==a)['net_forgotten'] for x in runs),
                'optimizer_steps':sum(next(r for r in x['arms'] if r['arm']==a)['total_steps'] for x in runs),
                'train_cpu_seconds':sum(next(r for r in x['arms'] if r['arm']==a)['total_training_cpu_seconds'] for x in runs)} for a in arms}
    return {'study':'V29_EXPLORATORY_SHARED_TRUST_AND_REUSE',
            'phase':'development_only','seeds':list(seeds),'arms':list(arms),
            'skill_families':list(v28.FAMILIES),'rules':list(v28.SKILLS),
            'source_cost_counted_once_per_seed':True,
            'trust_limit':TRUST_RMS_LIMIT,'ewc_importance_weight':IMPORTANCE,
            'steps_max':STEPS,'batch':BATCH,'training_conditions':'five tasks, 40/8/16 each, no replay',
            'results':runs,'summary':summary,'process_cpu_total_seconds':time.process_time()-started,
            'environment':{'torch':torch.__version__,'cpu_threads':torch.get_num_threads()},
            'limitations':['Native transformer frozen after source learning',
                'Current task IDs and full raw six-bit observations supplied',
                'Teacher source OR and four downstream Boolean operation families supplied',
                'All 64 state coordinates encoded without target labels',
                'Development seeds and heldout states reused for diagnostics; not sealed confirmation']}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--seeds',nargs='*',type=int,default=list(DEV_SEEDS))
    args=parser.parse_args()
    data=run_development(tuple(args.seeds))
    p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps({'summary':data['summary'],'seeds':data['seeds']},sort_keys=True),flush=True)

if __name__=='__main__':main()
