"""V32 exploratory local CPU: task-decision versus logit-level consolidation.

Contrasts share source pretraining, global unseen state splits, current-label
budgets, head capacity, steps and persistent Jacobian-diagonal memory.
The native transformer is frozen after supplied OR source pretraining. Earlier
labeled training examples never enter later gradient steps. No sealed seeds.
"""
from __future__ import annotations
import argparse
import json
import random
try:
    import resource
except ImportError:  # Windows CPU development
    resource=None
import time
from hashlib import sha256
from pathlib import Path
import torch
from torch.nn import functional as F
from . import neural_continual as v28
from .neural_concept_bridge import CFG, STATES, MentraLM, feature_bank, learn_source, source_accuracy, digest_module

DEV_SEEDS=(55001,55002,55003,55004,55005)
EXTENSION_DEV_SEEDS=(55021,55022,55023,55024,55025)
SEALED_SEEDS=(55101,55102,55103,55104,55105)
ALLOWED_SEEDS=DEV_SEEDS+EXTENSION_DEV_SEEDS
ARMS=('logit_ewc','decision_ewc','hard_decision_ewc','margin_logit_ewc','margin_decision_ewc')
N_TRAIN_OPTIONS=(16,24)
SOURCE_TRAIN=24
STEPS=120
BATCH=16
LR=.025
STRENGTH=120.
JAC_INPUTS=8
MARGIN_THRESHOLD=3.
MARGIN_WEIGHT=.25


def partitions(seed:int, task:int|None=None, n_train:int=16):
    if type(seed) is not int or seed not in ALLOWED_SEEDS:
        raise ValueError('V32_SEED_NOT_IN_DEVELOPMENT_ALLOWLIST')
    all_states=list(STATES)
    random.Random(f'MENTRA_V32_GLOBAL|{seed}').shuffle(all_states)
    heldout=tuple(all_states[:16]);pool=all_states[16:]
    if task is None:
        s=list(pool);random.Random(f'MENTRA_V32_SOURCE|{seed}').shuffle(s)
        return {'train':tuple(s[:SOURCE_TRAIN]), 'test':heldout,
                'source_non_test_pool':tuple(pool)}
    if type(task) is not int or not 0<=task<5 or n_train not in N_TRAIN_OPTIONS:
        raise ValueError('BAD_V32_TASK_OR_BUDGET')
    s=list(pool);random.Random(f'MENTRA_V32_SKILL|{seed}|{task}').shuffle(s)
    return {'train':tuple(s[:n_train]), 'val':tuple(s[24:32]),'test':heldout,
            'hash':sha256(bytes(s)).hexdigest()}


def source_bank(seed:int):
    src=partitions(seed)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    source=MentraLM(CFG)
    start=time.process_time()
    meta=learn_source(source,src['train'],steps=80,seed=seed)
    cpu=time.process_time()-start
    sha=digest_module(source)
    bank=feature_bank(source,expose_concept=True)
    return bank,{'source_test_correct_of_64':source_accuracy(source,STATES)[0],
                'source_train_count':SOURCE_TRAIN,'source_steps':meta['source_optimizer_steps'],
                'source_label_presentations':meta['source_example_presentations'],
                'source_cpu_seconds':cpu,'source_param_count':meta['source_trainable_parameters'],
                'source_hash':sha,'source_frozen':sha==digest_module(source) and
                                     not any(p.requires_grad for p in source.parameters()),
                'unseen_ids_hash':sha256(bytes(src['test'])).hexdigest(),
                'feature_floats':bank.numel()}


def importance_for_task(model, observed_x, task, method, observed_y):
    """Class-logit baseline or contrastive classification importance.

    Trace-match the new importance to old logit estimate to prevent stronger
    regularization alone from explaining a positive decision-gradient result.
    All calculations only use *current* training samples (optional labels).
    """
    jac=v28.routed_jacobians(model,observed_x,task)
    standard=jac.square().mean(dim=1).detach()
    if method=='logit':return standard,{'trace_scale':1., 'nonzero':int((standard>0).sum())}
    if method not in ('decision','hard'):
        raise ValueError('UNKNOWN_CONSOLIDATION_IMPORTANCE')
    diff=jac[:,1::2]-jac[:,0::2]
    if method=='decision':
        new=diff.square().mean(dim=1)
    else:
        with torch.no_grad():
            probs=model(observed_x,task).softmax(-1)
            pcorrect=probs.gather(1,observed_y[:,None]).squeeze(1)
            # Focus on currently difficult training decisions, with a finite floor.
            w=((1-pcorrect).clamp_min(.05))
            w=w/w.mean()
            new=(diff.square()*w[None,:]).mean(1)
    scale=standard.sum().clamp_min(1e-12)/new.sum().clamp_min(1e-12)
    return (new*scale).detach(),{'trace_scale':float(scale), 'nonzero':int((new>0).sum())}


@torch.no_grad()
def score(model,bank,task,ids):
    idx=torch.tensor(ids,dtype=torch.long)
    logits=model(bank[idx],task)
    y=v28.target(idx,task)
    return int((logits.argmax(-1)==y).sum())


def _learned_margin(logits,y):
    signal=(2*y.to(logits.dtype)-1)*(logits[:,1]-logits[:,0])
    return signal


def run_arm(seed:int,arm:str,bank:torch.Tensor,n_train:int=16):
    if type(seed) is not int or seed not in ALLOWED_SEEDS or arm not in ARMS:
        raise ValueError('V32_INVALID_ARM_OR_SEED')
    if n_train not in N_TRAIN_OPTIONS or bank.shape!=(64,31):
        raise ValueError('V32_INVALID_BUDGET_OR_FEATURES')
    torch.manual_seed(seed+909)
    model=v28.RoutedMultiHead()
    shared=tuple(model.shared.parameters());p=model.shared_parameter_count()
    imp=torch.zeros(p);anchors=torch.zeros(p)
    old_readout_hashes=[];stages=[];start=time.process_time();first_step_correct=[]
    fisher_method='hard' if arm=='hard_decision_ewc' else 'decision' if arm in ('decision_ewc','margin_decision_ewc') else 'logit'
    use_margin=arm.startswith('margin_')
    for task in range(5):
        split=partitions(seed,task,n_train)
        ids=torch.tensor(split['train'],dtype=torch.long)
        x=bank[ids];y=v28.target(ids,task)
        train_rng=torch.Generator().manual_seed(seed*100+task)
        optim=torch.optim.AdamW([*shared,*model.readouts[task].parameters()],lr=LR,weight_decay=0.)
        previous=torch.cat([z.detach().flatten() for z in shared])
        losses=[]
        for step in range(1,STEPS+1):
            chosen=torch.randint(len(ids),(BATCH,),generator=train_rng)
            logits=model(x[chosen],task)
            loss=F.cross_entropy(logits,y[chosen])
            if use_margin:
                loss=loss+MARGIN_WEIGHT*F.relu(MARGIN_THRESHOLD-_learned_margin(logits,y[chosen])).mean()
            if task>0:
                params=torch.cat([z.flatten() for z in shared])
                anchor=anchors/imp.clamp_min(1e-8)
                loss=loss+STRENGTH*(imp*(params-anchor).square()).sum()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            if step in (1,STEPS): losses.append(float(loss.detach()))
        if task==0:
            t0_correct=score(model,bank,task,split['test'])
            first_step_correct.append(t0_correct)
        # Current-task-only training points estimate consolidated importance.
        n_j=min(JAC_INPUTS,len(split['train']))
        obsids=torch.tensor(split['train'][:n_j],dtype=torch.long)
        current_fisher,diag=importance_for_task(model,bank[obsids],task,fisher_method,v28.target(obsids,task))
        now=torch.cat([z.detach().flatten() for z in shared]);imp+=current_fisher;anchors+=current_fisher*now
        hashes_ok=all(digest_module(model.readouts[i])==h for i,h in enumerate(old_readout_hashes))
        for z in model.readouts[task].parameters():z.requires_grad_(False)
        old_readout_hashes.append(digest_module(model.readouts[task]))
        with torch.no_grad():
            training_logits=model(x,task)
            training_margin=_learned_margin(training_logits,y)
        scores=[]
        for j in range(task+1):
            partition=partitions(seed,j,n_train)
            scores.append({'task':v28.SKILLS[j],'correct':score(model,bank,j,partition['test']),'total':16})
        stages.append({'task':v28.SKILLS[task], 'per_skill':scores, 'train_correct':score(model,bank,task,split['train']),
                       'validation_correct':score(model,bank,task,split['val']),
                       'training_margin_mean':float(training_margin.mean()),
                       'training_margin_min':float(training_margin.min()),
                       'loss_start_end':losses,
                       'shared_change_l2':float(torch.linalg.vector_norm(now-previous)),
                       'readout_hashes_unchanged':hashes_ok,
                       'fisher_trace_scale':diag['trace_scale'],
                       'fisher_samples':n_j, 'unique_training_labels':n_train,
                       'optimizer_steps':STEPS,'source_train_overlaps_test':False,
                       'split_sha':split['hash']})
    acquired=[s['per_skill'][-1]['correct'] for s in stages]
    final=[v['correct'] for v in stages[-1]['per_skill']]
    losses=[max(0,a-b) for a,b in zip(acquired,final)]
    return {'arm':arm,'seed':seed,'target_train_count':n_train,
            'acquired':sum(acquired),'final':sum(final),'net_forgetting':sum(acquired)-sum(final),
            'cell_forgetting':losses,'max_cell_forgetting':max(losses),
            'model_parameters':sum(q.numel() for q in model.parameters()),
            'consolidation_floats':p*2,
            'all_readouts_frozen':all(s['readout_hashes_unchanged'] for s in stages),
            'shared_updated_every_subsequent_skill':all(s['shared_change_l2']>1e-4 for s in stages[1:]),
            'optimizer_steps':5*STEPS,'target_label_presentations':5*STEPS*BATCH,
            'unique_target_training_labels':5*n_train,'old_training_labels_replayed':0,
            'total_training_cpu_seconds':time.process_time()-start,
            'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource is not None else None,
            'stages':stages}



def strict_retention_gate(arm_result, *, max_cell_loss=1, max_net_loss=2):
    """Fail closed on actual per-skill pre/post accuracy, not frozen readout hashes."""
    stages=arm_result.get('stages',[])
    if len(stages)!=5 or any(len(s.get('per_skill',[]))!=i+1 for i,s in enumerate(stages)):
        raise ValueError('INCOMPLETE_FIVE_SKILL_RESULTS')
    immediate=[s['per_skill'][-1]['correct'] for s in stages]
    final=[v['correct'] for v in stages[-1]['per_skill']]
    losses=[max(0,a-b) for a,b in zip(immediate,final)]
    return {'passed':max(losses)<=max_cell_loss and sum(immediate)-sum(final)<=max_net_loss,
            'max_cell_loss':max(losses),'net_loss':sum(immediate)-sum(final),
            'loss_by_skill':losses}


def run_dev(seeds=DEV_SEEDS,arms=ARMS,budgets=(16,)):
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in ALLOWED_SEEDS for s in seeds):
        raise ValueError('INVALID_OR_SEALED_SEEDS')
    runs=[]
    for seed in seeds:
        bank,source=source_bank(seed)
        untouched=set(partitions(seed)['test'])
        assert not untouched.intersection(partitions(seed)['train'])
        for skill in range(5):
            for budget in budgets:
                part=partitions(seed,skill,budget)
                assert not untouched.intersection(part['train']) and not untouched.intersection(part['val'])
        measures=[run_arm(seed,arm,bank,n_train) for n_train in budgets for arm in arms]
        runs.append({'seed':seed,'source':source,'measures':measures})
    summary={str(b):{a:{'final':sum(next(r for r in row['measures'] if r['arm']==a and r['target_train_count']==b)['final'] for row in runs),
                           'acquired':sum(next(r for r in row['measures'] if r['arm']==a and r['target_train_count']==b)['acquired'] for row in runs),
                           'net_forgetting':sum(next(r for r in row['measures'] if r['arm']==a and r['target_train_count']==b)['net_forgetting'] for row in runs),
                           'max_cell_forgetting':max(next(r for r in row['measures'] if r['arm']==a and r['target_train_count']==b)['max_cell_forgetting'] for row in runs),
                           'cpu_seconds':sum(next(r for r in row['measures'] if r['arm']==a and r['target_train_count']==b)['total_training_cpu_seconds'] for row in runs)} for a in arms} for b in budgets}
    return {'study':'V32_DECISION_JACOBIAN_CONSOLIDATION','status':'development_only',
            'seeds':list(seeds),'arms':list(arms),'budgets':list(budgets),
            'config':{'source_train':SOURCE_TRAIN,'steps_per_skill':STEPS,'batch':BATCH,'lr':LR,'importance':STRENGTH,
                      'jacobian_current_training_samples':JAC_INPUTS,'margin_threshold':MARGIN_THRESHOLD,
                      'margin_penalty':MARGIN_WEIGHT},
            'summary':summary,'runs':runs,
            'limitations':['Teacher-specified Boolean families and task identity','Native backbone frozen',
                           '64-state enumerable universe; raw bit observations and whole unlabeled feature bank available',
                           'Development results, not confirmation; no protected fresh seeds used'],
            'environment':{'torch':torch.__version__,'threads':torch.get_num_threads()}}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--seeds',nargs='*',type=int,default=list(DEV_SEEDS))
    p.add_argument('--budget',nargs='*',type=int,default=[16])
    p.add_argument('--arms',nargs='*',default=list(ARMS))
    args=p.parse_args()
    result=run_dev(tuple(args.seeds),tuple(args.arms),tuple(args.budget))
    Path(args.output).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps(result['summary'],sort_keys=True),flush=True)

if __name__=='__main__':main()
