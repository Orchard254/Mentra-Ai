"""V30 exploratory: where should a neural learner measure importance?

Compare identical 1,354-parameter routed shared representations and 2,048-float
online importance/anchor memory. The only experimental intervention is which
CURRENT task training inputs supply the old-skill parameter sensitivity at the
end of each skill. No prior labeled examples or old task targets are replayed.
Original MentraLM foundation pretrained once and frozen. This is CPU research
on six-bit tasks with explicit task routing, NOT general language learning.
"""
from __future__ import annotations
import json, argparse, random, time
from pathlib import Path
from hashlib import sha256
import torch
from torch.nn import functional as F
from .neural_continual import (STATES, CFG, MentraLM, digest_module, feature_bank, learn_source,
                               source_accuracy, SKILLS, target, RoutedMultiHead, routed_score,
                               routed_jacobians, STEPS, BATCH, LR, EWC_STRENGTH)

DEV_SEEDS=(54701,54702,54703,54704,54705)
FRESH_SEEDS=(54801,54802,54803,54804,54805)
ARMS=('first8','uncertain8','confident8','diverse8','all40')


def split(seed,skill):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS or type(skill) is not int or skill not in range(5):
        raise ValueError('INVALID_SEED_OR_SKILL')
    states=list(STATES)
    random.Random(f'MENTRA_V28_SPLIT|{seed}|{skill}').shuffle(states)
    return {'train':tuple(states[:40]),'val':tuple(states[40:48]),'test':tuple(states[48:]),
            'permutation_sha256':sha256(bytes(states)).hexdigest(),'teacher_label_used_for_split':False}


def native_source(seed):
    if seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError('INVALID_SEED')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    states=list(STATES);random.Random(seed+701).shuffle(states)
    model=MentraLM(CFG)
    source_meta=learn_source(model,states[:48],steps=80,seed=seed)
    digest=digest_module(model)
    bank=feature_bank(model,expose_concept=True)
    return model,bank,source_meta,digest,source_accuracy(model,STATES)[0]


def choose_samples(model,bank,skill,train,arm):
    """Always current-task TRAIN coordinates, without consulting task labels."""
    if arm not in ARMS:raise ValueError('INVALID_IMPORTANCE_ARM')
    if len(train)!=40:raise ValueError('EXPECTED_40_CURRENT_TRAIN_STATES')
    if arm=='first8':return tuple(train[:8])
    if arm=='all40':return tuple(train)
    with torch.no_grad():
        x=bank[torch.tensor(train,dtype=torch.long)]
        if arm in ('uncertain8','confident8'):
            logits=model(x,skill)
            score=(logits[:,1]-logits[:,0]).abs().tolist()
            ranks=sorted(range(len(train)),key=lambda i:(score[i],train[i]))
            if arm=='confident8':ranks=list(reversed(ranks))
            return tuple(train[i] for i in ranks[:8])
        if arm=='diverse8':
            # Greedy farthest-point coverage in FROZEN 31-feature space,
            # seeded by the first training state; no teacher answers.
            chosen=[0]
            while len(chosen)<8:
                chosen_set=set(chosen)
                best=max((i for i in range(len(train)) if i not in chosen_set),
                         key=lambda i:(min(float((x[i]-x[j]).square().sum()) for j in chosen),-train[i]))
                chosen.append(best)
            return tuple(train[i] for i in chosen)
    raise AssertionError('UNREACHABLE')


def run_arm(seed,arm,bank):
    if seed not in DEV_SEEDS+FRESH_SEEDS or arm not in ARMS or tuple(bank.shape)!=(64,31):raise ValueError('INVALID_TRIAL')
    torch.manual_seed(seed+909)
    model=RoutedMultiHead()
    shared_params=tuple(model.shared.parameters())
    width=sum(p.numel() for p in shared_params)
    importance=torch.zeros(width)
    anchors=torch.zeros(width)
    protected=0
    old_readout_hashes=[]; stages=[]
    for skill in range(5):
        part=split(seed,skill)
        states=torch.tensor(part['train'],dtype=torch.long)
        inputs=bank[states]
        y=target(states,skill)
        gen=torch.Generator().manual_seed(seed*100+skill)
        optimizer=torch.optim.AdamW([*shared_params,*model.readouts[skill].parameters()],lr=LR,weight_decay=0.0)
        before=torch.cat([p.detach().flatten().clone() for p in shared_params])
        started=time.process_time()
        streak=0;mastery=None
        for step in range(1,STEPS+1):
            ids=torch.randint(len(states),(BATCH,),generator=gen)
            loss=F.cross_entropy(model(inputs[ids],skill),y[ids])
            if protected:
                flat=torch.cat([p.flatten() for p in shared_params])
                optimum=anchors/importance.clamp_min(1e-8)
                loss=loss+EWC_STRENGTH*(importance*(flat-optimum).square()).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step%10==0:
                valid=routed_score(model,bank,skill,part['val'])[0]
                streak=streak+1 if valid>=7 else 0
                if mastery is None and streak>=2:mastery=step
        training_cpu=time.process_time()-started
        idx=choose_samples(model,bank,skill,part['train'],arm)
        importance_start=time.process_time()
        jacs=routed_jacobians(model,bank[torch.tensor(idx,dtype=torch.long)],skill)
        fisher=jacs.square().mean(dim=1)
        current=torch.cat([p.detach().flatten() for p in shared_params])
        importance+=fisher;anchors+=fisher*current;protected+=1
        importance_cpu=time.process_time()-importance_start
        old_stable=all(digest_module(model.readouts[i])==digest for i,digest in enumerate(old_readout_hashes))
        for p in model.readouts[skill].parameters():p.requires_grad_(False)
        old_readout_hashes.append(digest_module(model.readouts[skill]))
        after=torch.cat([p.detach().flatten() for p in shared_params])
        score_matrix=[]
        for old in range(skill+1):
            split_old=split(seed,old)
            score_matrix.append({'skill':SKILLS[old], 'test_correct':routed_score(model,bank,old,split_old['test'])[0],
                                 'test_total':16})
        stages.append({'skill':SKILLS[skill],'score_matrix':score_matrix,
                       'first_validation_mastery_step':mastery,
                       'importance_sample_states':idx,'importance_count':len(idx),
                       'train_correct':routed_score(model,bank,skill,part['train'])[0],
                       'test_correct_at_acquisition':score_matrix[-1]['test_correct'],
                       'prior_readouts_unchanged':old_stable,
                       'shared_parameter_update_l2':float(torch.linalg.vector_norm(after-before)),
                       'training_cpu_sec':training_cpu,
                       'importance_cpu_sec':importance_cpu,
                       'optimizer_steps':STEPS,'current_label_presentations':STEPS*BATCH})
    acq=sum(s['score_matrix'][-1]['test_correct'] for s in stages)
    final=sum(s['test_correct'] for s in stages[-1]['score_matrix'])
    return {'arm':arm,'stages':stages,'acquisition_correct':acq,'final_correct':final,
            'forgotten':acq-final, 'possible':80,'model_parameters':width+5*66,
            'protection_memory_floats':2*width,
            'old_readouts_unchanged':all(s['prior_readouts_unchanged'] for s in stages),
            'old_labeled_examples_replayed':0,
            'optimizer_steps':5*STEPS,'label_presentations':5*STEPS*BATCH}


def run_study(seeds):
    if type(seeds) not in (tuple,list) or not seeds or len(set(seeds))!=len(seeds) or any(x not in DEV_SEEDS+FRESH_SEEDS for x in seeds):raise ValueError('BAD_SEEDS')
    rows=[]
    for seed in seeds:
        src,bank,cost,digest,accuracy=native_source(seed)
        arms=[run_arm(seed,arm,bank) for arm in ARMS]
        rows.append({'seed':seed,'source_correct_64':accuracy,'source_hash':digest,
                     'source_unchanged':digest_module(src)==digest,
                     'source_training':cost,'arms':arms})
    aggregate={arm:{
      'acquisition_correct':sum(next(x for x in s['arms'] if x['arm']==arm)['acquisition_correct'] for s in rows),
      'final_correct':sum(next(x for x in s['arms'] if x['arm']==arm)['final_correct'] for s in rows),
      'forgotten':sum(next(x for x in s['arms'] if x['arm']==arm)['forgotten'] for s in rows),
      'importance_cpu_sec':sum(sum(st['importance_cpu_sec'] for st in next(x for x in s['arms'] if x['arm']==arm)['stages']) for s in rows),
      'training_cpu_sec':sum(sum(st['training_cpu_sec'] for st in next(x for x in s['arms'] if x['arm']==arm)['stages']) for s in rows),
     } for arm in ARMS}
    return {'study':'MENTRA_V30_NEURAL_IMPORTANCE_SAMPLE_SELECTION',
            'seeds':list(seeds),'arms':list(ARMS),'aggregate':aggregate,'rows':rows,
            'limitations':['Five hand-defined six-bit tasks with explicit task route.',
                           'Pretrained native Transformer and entire 64-state feature bank frozen.',
                           'Importance selected from current-task training inputs only, no old targets replayed.',
                           'Uniform supervised training steps and parameters, different Jacobian computation cost.']}


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--phase',choices=('development','fresh'),required=True)
    a.add_argument('--output',required=True)
    args=a.parse_args()
    if args.phase=='fresh' and not Path('docs/research/NATIVE_IMPORTANCE_COVERAGE_V30_PREREG_2026-11-10.md').is_file():
        raise RuntimeError('NO_PROSPECTIVE_LOCK')
    data=run_study(DEV_SEEDS if args.phase=='development' else FRESH_SEEDS)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(json.dumps(data['aggregate'],sort_keys=True))
if __name__=='__main__':main()
