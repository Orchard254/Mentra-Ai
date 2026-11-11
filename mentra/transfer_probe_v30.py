"""V30 exploratory rehearsal-free neural transfer probe, development only.

Explicit task routing + raw binary observations and teacher-defined source OR.
All arms share architecture/optimizer/target splits. This is *not* autonomous
rule invention or native Transformer plasticity. No V28/V29 sealed seeds.
"""
from __future__ import annotations
from hashlib import sha256
import time
import random
import torch
from torch.nn import functional as F
from . import neural_continual as base
from .neural_concept_bridge import CFG, STATES, MentraLM, feature_bank, learn_source, source_accuracy, source_label, digest_module, native_tokens

DEV_SEEDS=(54701,54702,54703)
EXPLORATORY_EXTENSION_SEEDS=(54721,54722,54723,54724,54725)
GLOBAL_HOLDOUT_DEV_SEEDS=(54901,54902,54903,54904,54905)
ALL_DEV_SEEDS=DEV_SEEDS+EXPLORATORY_EXTENSION_SEEDS+GLOBAL_HOLDOUT_DEV_SEEDS
SEALED_SEEDS=(54801,54802,54803,54804,54805)
ARMS=('pretrained','raw_only','random_native','pretrained_hidden_only','concept_only','oracle_source','mislabelled_source')
STEPS=120;BATCH=16;LR=0.025;IMPORTANCE=120.0;SHARED_LR_FACTOR=1.0
TRAIN_COUNTS=(8,16,24)
FISHER_SAMPLES=8

def task_split(seed,task,n_train):
    if seed not in ALL_DEV_SEEDS or type(task) is not int or not 0<=task<5 or n_train not in TRAIN_COUNTS:
        raise ValueError('INVALID_OR_PROTECTED_SEED_TASK_OR_BUDGET')
    ids=list(STATES);random.Random(f'MENTRA_V30|{seed}|{task}').shuffle(ids)
    return {'train':tuple(ids[:n_train]),'validation':tuple(ids[24:32]),'test':tuple(ids[32:]),
            'permutation_sha256':sha256(bytes(ids)).hexdigest()}

def prepare_banks(seed,source_train_count=48,*,source_ids=None):
    if seed not in ALL_DEV_SEEDS or source_train_count not in (24,48):raise ValueError('PROTECTED_SEED_OR_SOURCE_BUDGET')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    ids=list(STATES);random.Random(seed+701).shuffle(ids)
    if source_ids is not None:
        if len(source_ids)!=source_train_count or len(set(source_ids))!=source_train_count or not set(source_ids).issubset(set(STATES)):
            raise ValueError('INVALID_EXPLICIT_SOURCE_IDS')
        ids=list(source_ids)+[x for x in ids if x not in source_ids]
    source=MentraLM(CFG)
    random_bank=feature_bank(source,expose_concept=True)
    start=time.process_time()
    meta=learn_source(source,ids[:source_train_count],steps=80,seed=seed)
    train_cpu=time.process_time()-start
    pretrained=feature_bank(source,expose_concept=True)
    source_hash=digest_module(source)
    raw=pretrained.clone();raw[:,:25]=0.0;raw[:,24]=0.5
    hidden=pretrained.clone();hidden[:,24]=0.5
    concept=raw.clone();concept[:,24]=pretrained[:,24]
    oracle=raw.clone();oracle[:,24]=source_label(torch.arange(64,dtype=torch.long)).float()
    # Compute a matched wrong-rule training control from identical native initialization.
    # Its source labels are permuted across the SAME source-training coordinates.
    # The 80 steps and 24/48 source observations match the true-source arm.
    torch.manual_seed(seed)
    corrupted=MentraLM(CFG)
    label_ids=torch.tensor(ids[:source_train_count],dtype=torch.long)
    x_wrong=native_tokens(label_ids)
    truth=source_label(label_ids)
    shuffle=torch.randperm(len(label_ids),generator=torch.Generator().manual_seed(seed+551))
    wrong_labels=truth[shuffle]
    wrong_opt=torch.optim.AdamW(corrupted.parameters(),lr=.003)
    draw=torch.Generator().manual_seed(seed)
    for step in range(80):
        ix=torch.randint(len(label_ids),(32,),generator=draw)
        logits,_=corrupted(x_wrong[ix])
        wrong_loss=F.cross_entropy(logits[:,-1,:2],wrong_labels[ix])
        wrong_opt.zero_grad(set_to_none=True);wrong_loss.backward();wrong_opt.step()
    wrong_bank=feature_bank(corrupted,expose_concept=True)
    corrupt_source_correct=source_accuracy(corrupted,STATES)[0]
    for p in corrupted.parameters():p.requires_grad_(False)
    return dict(pretrained=pretrained,raw_only=raw,random_native=random_bank,
                mislabelled_source=wrong_bank,
                pretrained_hidden_only=hidden,concept_only=concept,oracle_source=oracle),{
        'source_correct_of_64':source_accuracy(source,STATES)[0],
        'source_teacher_training_states':source_train_count,
        'negative_control_wrong_source_correct_of_64':corrupt_source_correct,'source_optimizer_steps':80,
        'source_label_presentations':80*32,
        'source_train_cpu_seconds':train_cpu,
        'source_fingerprint_stable':digest_module(source)==source_hash,
        'native_parameters':sum(p.numel() for p in source.parameters())}

@torch.no_grad()
def score(model,bank,task,states):
    ids=torch.tensor(tuple(states),dtype=torch.long)
    return int((model(bank[ids],task).argmax(-1)==base.target(ids,task)).sum())

def run_arm(seed,arm,bank,n_train,*,splitter=None):
    if seed not in ALL_DEV_SEEDS or arm not in ARMS or n_train not in TRAIN_COUNTS or tuple(bank.shape)!=(64,31):
        raise ValueError('BAD_ARM')
    split_fn=task_split if splitter is None else splitter
    torch.manual_seed(seed+909)
    model=base.RoutedMultiHead()
    params=tuple(model.shared.parameters())
    p=sum(x.numel() for x in params)
    importance=torch.zeros(p)
    weighted=torch.zeros(p)
    fingerprints=[];steps=[];start_all=time.process_time()
    for t in range(5):
        part=split_fn(seed,t,n_train)
        ids=torch.tensor(part['train'],dtype=torch.long)
        x=bank[ids];y=base.target(ids,t)
        optim=torch.optim.AdamW([{'params':list(params),'lr':LR*SHARED_LR_FACTOR},
                                 {'params':list(model.readouts[t].parameters()),'lr':LR}],weight_decay=0)
        rng=torch.Generator().manual_seed(seed*100+t)
        flat_before=torch.cat([v.detach().flatten() for v in params])
        for step in range(STEPS):
            take=torch.randint(len(ids),(BATCH,),generator=rng)
            loss=F.cross_entropy(model(x[take],t),y[take])
            if t>0:
                flat=torch.cat([v.flatten() for v in params])
                anchor=weighted/importance.clamp_min(1e-8)
                loss=loss+IMPORTANCE*(importance*(flat-anchor).square()).sum()
            optim.zero_grad(set_to_none=True);loss.backward();optim.step()
        own=bank[torch.tensor(part['train'][:min(FISHER_SAMPLES,n_train)],dtype=torch.long)]
        j=base.routed_jacobians(model,own,t)
        f=j.square().mean(1)
        flat=torch.cat([v.detach().flatten() for v in params]);importance+=f;weighted+=f*flat
        previous_unchanged=all(digest_module(model.readouts[k])==fingerprints[k] for k in range(t))
        for parameter in model.readouts[t].parameters():parameter.requires_grad_(False)
        fingerprints.append(digest_module(model.readouts[t]))
        evaluations=[]
        for old in range(t+1):
            old_split=split_fn(seed,old,n_train)
            evaluations.append({'skill':base.SKILLS[old], 'test_correct':score(model,bank,old,old_split['test']), 'total':len(old_split['test'])})
        steps.append({'skill':base.SKILLS[t],'step_count':STEPS,'current_training_states':n_train,
                      'train_correct':score(model,bank,t,part['train']),
                      'validation_correct':score(model,bank,t,part['validation']),
                      'per_skill':evaluations,'prior_readouts_unchanged':previous_unchanged,
                      'shared_torso_move':float(torch.linalg.vector_norm(flat-flat_before)),
                      'split_sha256':part['permutation_sha256']})
    acquired=sum(stage['per_skill'][-1]['test_correct'] for stage in steps)
    final=sum(z['test_correct'] for z in steps[-1]['per_skill'])
    return {'arm':arm,'seed':seed,'train_count':n_train,'acquired':acquired,'final':final,'forgotten':acquired-final,
            'shared_lr_factor':SHARED_LR_FACTOR,'steps':STEPS*5,'task_label_presentations':STEPS*BATCH*5,
            'unique_task_teacher_labels':n_train*5,'validation_teacher_checks':8*5,
            'old_labeled_rehearsal':0,'shared_params':p,'readout_params':model.per_task_parameter_count(),
            'fisher_sample_count':min(FISHER_SAMPLES,n_train),'persisted_consolidation_floats':p*2,'stage_scores':steps,
            'old_readouts_unchanged':all(s['prior_readouts_unchanged'] for s in steps),
            'train_process_cpu_seconds':time.process_time()-start_all}

def run_dev(seeds=DEV_SEEDS,budgets=TRAIN_COUNTS,arms=ARMS,source_train_count=48):
    if not seeds or any(s not in ALL_DEV_SEEDS for s in seeds) or len(seeds)!=len(set(seeds)):
        raise ValueError('BAD_DEV_BATCH')
    records=[]
    for seed in seeds:
        banks,source=prepare_banks(seed,source_train_count)
        for n_train in budgets:
            for arm in arms:
                records.append(run_arm(seed,arm,banks[arm],n_train))
        records.append({'seed':seed,'source':source})
    summaries={str(n):{arm:{'final':sum(r['final'] for r in records if r.get('arm')==arm and r['train_count']==n),
                            'acquired':sum(r['acquired'] for r in records if r.get('arm')==arm and r['train_count']==n),
                            'forgetting':sum(r['forgotten'] for r in records if r.get('arm')==arm and r['train_count']==n),
                            'teacher_labels':sum(r['unique_task_teacher_labels'] for r in records if r.get('arm')==arm and r['train_count']==n)} for arm in arms} for n in budgets}
    return {'phase':'development_only','source_train_count':source_train_count,'seeds':list(seeds),'budgets':list(budgets),'arm_names':list(arms),
            'records':records,'summaries':summaries, 'notes':['No old examples/labels trained in new task',
            'Source OR is teacher supplied and count source_train_count teacher labels per seed',
            'All skills explicitly provided as XOR,AND,OR,XOR,NAND. Not autonomous rules.',
            'Full 64 coordinate feature bank cached before downstream training without labels',
            'Native Transformer frozen after source training']}

if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    result=run_dev();Path(args.out).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result['summaries'],sort_keys=True),flush=True)
