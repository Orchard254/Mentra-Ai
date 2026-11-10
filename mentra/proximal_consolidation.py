"""V32 DEV: decoupled proximal consolidation of shared neural weights.

Same native frozen Mentor source, five routed hand-defined tasks, 1354 trainable
head parameters and two 1024-float importance/anchor buffers as V28. New labels
only are used in each later optimizer. This is not a general learning result.
"""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
import torch
from torch.nn import functional as F
from .neural_continual import (STATES,CFG,MentraLM,learn_source,feature_bank,
    digest_module,source_accuracy,target,SKILLS,RoutedMultiHead,routed_score,
    routed_jacobians,STEPS,BATCH,LR,EWC_STRENGTH)

DEV_SEEDS=(55201,55202,55203,55204,55205)
FRESH_SEEDS=(55301,55302,55303,55304,55305)
IDENTITY_SEED=54701
ARMS=('ewc_baseline','prox_quarter','prox_one','prox_four','prox_diverse')
PROX_SCALE={'prox_quarter':.25,'prox_one':1.,'prox_four':4.,'prox_diverse':1.}

def split(seed,task):
    if seed not in DEV_SEEDS+FRESH_SEEDS+(IDENTITY_SEED,) or type(seed) is not int or type(task) is not int or task not in range(5):
        raise ValueError('UNREGISTERED_SPLIT')
    x=list(STATES);random.Random(f'MENTRA_V28_SPLIT|{seed}|{task}').shuffle(x)
    return {'train':tuple(x[:40]),'val':tuple(x[40:48]),'test':tuple(x[48:]),'hash':sha256(bytes(x)).hexdigest()}

def native_source(seed):
    if seed not in DEV_SEEDS+FRESH_SEEDS+(IDENTITY_SEED,):raise ValueError('UNREGISTERED_SOURCE')
    torch.set_num_threads(2);torch.manual_seed(seed)
    x=list(STATES);random.Random(seed+701).shuffle(x)
    model=MentraLM(CFG);cost=learn_source(model,x[:48],steps=80,seed=seed)
    h=digest_module(model);bank=feature_bank(model,expose_concept=True)
    return model,bank,cost,h,source_accuracy(model,STATES)[0]

def proximal_step(shared,importance,anchors,scale):
    """Apply argmin quadratic proximity after current-task-only optimizer step.

    For each scalar parameter, proximal objective is:
        0.5*(x-x_adam)^2 + LR*scale*strength*I*(x-old_anchor)^2
    This separates Adam's current-data moments from importance regularization.
    """
    if scale<=0 or not isinstance(scale,(float,int)):raise ValueError('BAD_PROX_SCALE')
    flat=torch.cat([p.detach().reshape(-1) for p in shared])
    anchor=anchors/importance.clamp_min(1e-8)
    strength=2*LR*scale*EWC_STRENGTH*importance
    revised=(flat+strength*anchor)/(1+strength)
    with torch.no_grad():
        pos=0
        for p in shared:
            count=p.numel();p.copy_(revised[pos:pos+count].view_as(p));pos+=count
    return float(torch.linalg.vector_norm(revised-flat))

def diverse_states(bank,train):
    x=bank[torch.tensor(train,dtype=torch.long)]
    selected=[0]
    while len(selected)<8:
        taken=set(selected)
        j=max((z for z in range(len(train)) if z not in taken),
              key=lambda z:(min(float((x[z]-x[k]).square().sum()) for k in selected),-train[z]))
        selected.append(j)
    return tuple(train[k] for k in selected)

def run_arm(seed,arm,bank):
    if seed not in DEV_SEEDS+FRESH_SEEDS+(IDENTITY_SEED,) or arm not in ARMS or tuple(bank.shape)!=(64,31):
        raise ValueError('INVALID_RUN')
    torch.manual_seed(seed+909);net=RoutedMultiHead()
    shared=tuple(net.shared.parameters());P=sum(p.numel() for p in shared)
    importance=torch.zeros(P);anchors=torch.zeros(P)
    protected=0;fingerprints=[];stages=[]
    for skill in range(5):
        part=split(seed,skill);states=torch.tensor(part['train'],dtype=torch.long)
        X=bank[states];y=target(states,skill)
        sampler=torch.Generator().manual_seed(seed*100+skill)
        opt=torch.optim.AdamW([*shared,*net.readouts[skill].parameters()],lr=LR,weight_decay=0.)
        before=torch.cat([p.detach().flatten().clone() for p in shared]);prox_l2=0.
        cpu0=time.process_time();streak=0;mastery=None
        for step in range(1,STEPS+1):
            ii=torch.randint(len(states),(BATCH,),generator=sampler)
            ce=F.cross_entropy(net(X[ii],skill),y[ii])
            if protected and arm=='ewc_baseline':
                flat=torch.cat([p.reshape(-1) for p in shared]);anchor=anchors/importance.clamp_min(1e-8)
                loss=ce+EWC_STRENGTH*(importance*(flat-anchor).square()).sum()
            else:loss=ce
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if protected and arm in PROX_SCALE:
                prox_l2+=proximal_step(shared,importance,anchors,PROX_SCALE[arm])
            if step%10==0:
                v=routed_score(net,bank,skill,part['val'])[0]
                streak=streak+1 if v>=7 else 0
                if mastery is None and streak>=2:mastery=step
        train_time=time.process_time()-cpu0
        selected=diverse_states(bank,part['train']) if arm=='prox_diverse' else tuple(part['train'][:8])
        cpu0=time.process_time()
        js=routed_jacobians(net,bank[torch.tensor(selected,dtype=torch.long)],skill)
        f=js.square().mean(dim=1)
        at=torch.cat([p.detach().flatten() for p in shared])
        importance+=f;anchors+=f*at;protected+=1
        importance_time=time.process_time()-cpu0
        all_old_unchanged=all(digest_module(net.readouts[k])==h for k,h in enumerate(fingerprints))
        for p in net.readouts[skill].parameters():p.requires_grad_(False)
        fingerprints.append(digest_module(net.readouts[skill]))
        after=torch.cat([p.detach().flatten() for p in shared])
        scores=[routed_score(net,bank,prior,split(seed,prior)['test'])[0] for prior in range(skill+1)]
        stages.append({'after_skill':SKILLS[skill],'test_vector':scores,
            'train_correct':routed_score(net,bank,skill,part['train'])[0],
            'val_correct':routed_score(net,bank,skill,part['val'])[0],
            'acquisition_test_correct':scores[-1],
            'previous_head_hashes_unchanged':all_old_unchanged,
            'shared_movement_l2':float(torch.linalg.vector_norm(after-before)),
            'proximal_total_update_l2':prox_l2,
            'importance_states':selected,'split_sha256':part['hash'],
            'first_validation_mastery_step':mastery,
            'training_cpu_seconds':train_time,'importance_cpu_seconds':importance_time,
            'optimizer_steps':STEPS,'label_presentations':STEPS*BATCH})
    acquisition=sum(s['acquisition_test_correct'] for s in stages)
    final=sum(stages[-1]['test_vector'])
    return {'arm':arm,'acquisition_correct':acquisition,'final_correct':final,
        'net_forgotten':acquisition-final,'final_possible':80,
        'stored_model_parameter_slots':sum(p.numel() for p in net.parameters()),
        'protection_float_values':2*P,'old_labeled_examples_replayed':0,
        'all_old_readout_hashes_unchanged':all(x['previous_head_hashes_unchanged'] for x in stages),
        'shared_updated_every_later_skill':all(x['shared_movement_l2']>1e-8 for x in stages[1:]),
        'optimizer_steps':5*STEPS,'label_presentations':5*STEPS*BATCH,'stages':stages}

def run_study(seeds):
    if not isinstance(seeds,(list,tuple)) or not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('UNREGISTERED_SEEDS')
    rows=[]
    for seed in seeds:
        source,bank,cost,sha,acc=native_source(seed)
        arms=[run_arm(seed,arm,bank) for arm in ARMS]
        rows.append({'seed':seed,'native_source_correct_of_64':acc,
            'native_source_sha256':sha,'native_source_unchanged':digest_module(source)==sha,
            'source_training':cost,'arms':arms})
    summary={}
    for arm in ARMS:
        a=[next(x for x in row['arms'] if x['arm']==arm) for row in rows]
        summary[arm]={'final_correct':sum(x['final_correct'] for x in a),
            'acquisition_correct':sum(x['acquisition_correct'] for x in a),
            'net_forgotten':sum(x['net_forgotten'] for x in a),
            'per_seed_final':[x['final_correct'] for x in a],
            'per_seed_forgotten':[x['net_forgotten'] for x in a],
            'training_cpu_seconds':sum(sum(s['training_cpu_seconds'] for s in x['stages']) for x in a),
            'importance_cpu_seconds':sum(sum(s['importance_cpu_seconds'] for s in x['stages']) for x in a)}
    return {'study':'MENTRA_V32_PROXIMAL_CONSOLIDATION','seeds':list(seeds),
        'arms':list(ARMS),'summary':summary,'rows':rows,
        'limitations':['Fixed hand-authored six-bit target skills and explicit routing',
            'Native source pretrained then frozen, not shared-weight native Transformer training',
            'No prior skill labels replayed; readouts frozen after each skill',
            'Fixed examples and optimizer steps per skill; no decreasing marginal cost proof']}

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--phase',required=True,choices=('development','fresh'))
    cli.add_argument('--output',required=True);a=cli.parse_args()
    if a.phase=='fresh' and not Path('docs/research/NATIVE_PROXIMAL_V32_PREREG_2026-11-10.md').exists():
        raise RuntimeError('NO_LOCKED_PREREG')
    result=run_study(DEV_SEEDS if a.phase=='development' else FRESH_SEEDS)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'seeds':result['seeds'],'summary':result['summary']},sort_keys=True))

if __name__=='__main__':main()
