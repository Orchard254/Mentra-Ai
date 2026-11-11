"""V34 exploratory upper bound: supplied task-bit canonicalization and neural reuse.

Task relevant-bit selection is a MANUALLY SUPPLIED inductive bias. It is not
neural rule discovery. Copying an older XOR task readout is rehearsal-free but
requires the externally known XOR family. Test whether this alignment enables
causal reuse on a different bit at lower target-teacher/optimizer cost.
"""
from __future__ import annotations
import random,time,json,argparse
from pathlib import Path
from hashlib import sha256
import torch
from torch.nn import functional as F
from . import neural_continual as base
from .neural_concept_bridge import CFG, STATES, MentraLM, feature_bank, learn_source, source_accuracy, digest_module

DEV_SEEDS=(55201,55202,55203,55204,55205)
SEALED_SEEDS=(55301,55302,55303,55304,55305)
FAMILIES=base.FAMILIES
ARMS=('unaligned_cold_120','canonical_cold_120','canonical_copy_120','canonical_cold_0',
      'canonical_wrong_copy_0','canonical_xor_copy_0','unaligned_xor_copy_0',
      'canonical_cold_20','canonical_xor_copy_20','canonical_raw_xor_copy_0')
SKILL_SELECTED_BITS=(2,3,4,5,2)


def split(seed,task=None,n_train=16):
    if type(seed) is not int or seed not in DEV_SEEDS:raise ValueError('V34_NOT_DEV_SEED')
    states=list(STATES);random.Random(f'V34_GLOBAL|{seed}').shuffle(states)
    test=tuple(states[:16]);pool=states[16:]
    if task is None:
        r=list(pool);random.Random(f'V34_SOURCE|{seed}').shuffle(r)
        return {'train':tuple(r[:24]),'test':test,'pool':tuple(pool)}
    if type(task) is not int or not 0<=task<5 or n_train not in (16,24):
        raise ValueError('V34_BAD_TASK_OR_BUDGET')
    r=list(pool);random.Random(f'V34_TASK|{seed}|{task}').shuffle(r)
    return {'train':tuple(r[:n_train]),'val':tuple(r[24:32]),'test':test}


def native_bank(seed):
    source_train=split(seed)['train']
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model=MentraLM(CFG)
    started=time.process_time()
    meta=learn_source(model,source_train,steps=80,seed=seed)
    source_cpu=time.process_time()-started
    digest=digest_module(model)
    return feature_bank(model,expose_concept=True),{
        'source_correct_of_64':source_accuracy(model,STATES)[0],
        'source_frozen':digest==digest_module(model) and not any(p.requires_grad for p in model.parameters()),
        'source_steps':meta['source_optimizer_steps'],'source_label_presentations':meta['source_example_presentations'],
        'source_unique_labels':len(source_train),'source_cpu_seconds':source_cpu,
        'source_param_count':meta['source_trainable_parameters']}


def canonical_banks(bank,mode='canonical'):
    if bank.shape!=(64,31) or mode not in ('canonical','canonical_raw','unaligned'):
        raise ValueError('BAD_V34_FEATURES')
    out=[]
    for task in range(5):
        x=bank.clone()
        if mode!='unaligned':
            # A supplied TASK-BIT SELECTOR moves bit2/3/4/5 into the same slot.
            # Hide original 24 native channels and nonselected target raw bits.
            x[:,:24]=0
            x[:,27:]=0
            raw=bank[:,25+SKILL_SELECTED_BITS[task]]
            x[:,27]=raw
            if mode=='canonical_raw':x[:,24]=.5
        out.append(x)
    return out


@torch.no_grad()
def score(model,banks,task,states):
    idx=torch.tensor(states,dtype=torch.long)
    return int((model(banks[task][idx],task).argmax(-1)==base.target(idx,task)).sum())


def run_arm(seed,arm,bank,n_train=16):
    if seed not in DEV_SEEDS or arm not in ARMS or n_train not in (16,24):
        raise ValueError('INVALID_V34_TRIAL')
    mode='canonical_raw' if arm=='canonical_raw_xor_copy_0' else 'unaligned' if arm.startswith('unaligned') else 'canonical'
    banks=canonical_banks(bank,mode=mode)
    torch.manual_seed(seed+909)
    model=base.RoutedMultiHead()
    shared=tuple(model.shared.parameters());p=model.shared_parameter_count()
    imp=torch.zeros(p);anchors=torch.zeros(p)
    old_hashes=[];stages=[];started=time.process_time()
    for task in range(5):
        part=split(seed,task,n_train)
        ids=torch.tensor(part['train'],dtype=torch.long)
        x=banks[task][ids]
        rng=torch.Generator().manual_seed(seed*100+task)
        copy_kind=None
        if task==3:
            if 'xor_copy' in arm or arm=='canonical_copy_120':copy_kind=0
            elif 'wrong_copy' in arm:copy_kind=1
        if copy_kind is not None:
            with torch.no_grad():
                model.readouts[task].weight.copy_(model.readouts[copy_kind].weight)
                model.readouts[task].bias.copy_(model.readouts[copy_kind].bias)
        steps=0 if task==3 and arm.endswith('_0') else 20 if task==3 and arm.endswith('_20') else 120
        y=base.target(ids,task) if steps>0 else None  # zero-shot task: no target teacher reads in gradient context
        optim=torch.optim.AdamW([*shared,*model.readouts[task].parameters()],lr=.025,weight_decay=0)
        before=torch.cat([s.detach().flatten() for s in shared])
        zero_shot=score(model,banks,task,part['test']) if task==3 else None
        for step in range(steps):
            picked=torch.randint(len(ids),(16,),generator=rng)
            logits=model(x[picked],task)
            loss=F.cross_entropy(logits,y[picked])
            if task>0:
                params=torch.cat([s.flatten() for s in shared]);anchor=anchors/imp.clamp_min(1e-8)
                loss=loss+120*(imp*(params-anchor).square()).sum()
            optim.zero_grad(set_to_none=True);loss.backward();optim.step()
        obs=torch.tensor(part['train'][:8],dtype=torch.long)
        j=base.routed_jacobians(model,banks[task][obs],task)
        fisher=j.square().mean(1)
        now=torch.cat([s.detach().flatten() for s in shared])
        imp+=fisher;anchors+=fisher*now
        old_readouts_intact=all(digest_module(model.readouts[i])==old_hashes[i] for i in range(task))
        for q in model.readouts[task].parameters():q.requires_grad_(False)
        old_hashes.append(digest_module(model.readouts[task]))
        evaluations=[score(model,banks,older,split(seed,older,n_train)['test']) for older in range(task+1)]
        stages.append({'task':base.SKILLS[task],'operator':FAMILIES[task], 'steps':steps,
                       'target_unique_teacher_labels':0 if steps==0 else n_train,
                       'target_label_presentations':steps*16,
                       'test_correct_per_task':evaluations,
                       'zero_shot_correct_before_training':zero_shot,
                       'train_correct':score(model,banks,task,part['train']),
                       'validation_correct':score(model,banks,task,part['val']),
                       'prior_readouts_unchanged':old_readouts_intact,
                       'shared_update_l2':float(torch.linalg.vector_norm(now-before))})
    acquired=[s['test_correct_per_task'][-1] for s in stages]
    final=stages[-1]['test_correct_per_task']
    return {'seed':seed,'arm':arm,'budget':n_train,'final':sum(final),'acquired':sum(acquired),
            'net_forgetting':sum(acquired)-sum(final),'max_cell_loss':max(max(0,a-b) for a,b in zip(acquired,final)),
            'skill4_heldout_at_acquisition':stages[3]['test_correct_per_task'][-1],
            'skill4_zero_shot_before_train':stages[3]['zero_shot_correct_before_training'],
            'skill4_steps':stages[3]['steps'],'total_optimizer_steps':sum(s['steps'] for s in stages),
            'total_target_label_presentations':sum(s['target_label_presentations'] for s in stages),
            'total_target_unique_teacher_labels':sum(s['target_unique_teacher_labels'] for s in stages),
            'model_parameters':sum(q.numel() for q in model.parameters()),
            'shared_torso_parameters':p,'persistent_consolidation_floats':2*p,
            'feature_cache_floats_per_task':bank.numel(),'task_bit_alignment_supplied':mode!='unaligned',
            'last_skill_readouts_frozen':all(s['prior_readouts_unchanged'] for s in stages),
            'target_teacher_used_for_training_fourth_skill':False if stages[3]['steps']==0 else True,
            'training_cpu_seconds':time.process_time()-started,
            'stages':stages}



def strict_retention_gate(result, *, max_cell_loss=1, require_full_acquisition=True):
    """Return strict per-task retention separately from acquisition mastery."""
    stages=result.get('stages',[])
    if len(stages)!=5 or any(len(s.get('test_correct_per_task',[]))!=i+1 for i,s in enumerate(stages)):
        raise ValueError('INCOMPLETE_V34_FIVE_SKILL_CHAIN')
    acquired=[s['test_correct_per_task'][-1] for s in stages]
    final=stages[-1]['test_correct_per_task']
    lost=[max(0,a-b) for a,b in zip(acquired,final)]
    retention_pass=max(lost)<=max_cell_loss
    mastery_pass=all(x>=15 for x in acquired) if require_full_acquisition else True
    return {'retention_pass':retention_pass,'acquisition_mastery_pass':mastery_pass,
            'joint_pass':retention_pass and mastery_pass,'cell_losses':lost,'immediate':acquired,'final':final}


def run_dev(seeds=DEV_SEEDS,arms=ARMS,budgets=(16,)):
    if not seeds or any(s not in DEV_SEEDS for s in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError('PROTECTED_OR_DUPLICATE_SEEDS')
    records=[];sources=[]
    for seed in seeds:
        bank,meta=native_bank(seed);sources.append({'seed':seed,**meta})
        heldout=set(split(seed)['test'])
        assert not heldout.intersection(split(seed)['train'])
        for t in range(5):
            for count in budgets:
                sp=split(seed,t,count)
                assert not heldout.intersection(sp['train']) and not heldout.intersection(sp['val'])
        for budget in budgets:
            for arm in arms:records.append(run_arm(seed,arm,bank,budget))
    summary={str(n):{arm:{'final':sum(r['final'] for r in records if r['arm']==arm and r['budget']==n),
                             'acquired':sum(r['acquired'] for r in records if r['arm']==arm and r['budget']==n),
                             'skill4_acquired':sum(r['skill4_heldout_at_acquisition'] for r in records if r['arm']==arm and r['budget']==n),
                             'skill4_pretrain_zero_shot':sum(r['skill4_zero_shot_before_train'] for r in records if r['arm']==arm and r['budget']==n),
                             'net_forgetting':sum(r['net_forgetting'] for r in records if r['arm']==arm and r['budget']==n),
                             'steps':sum(r['total_optimizer_steps'] for r in records if r['arm']==arm and r['budget']==n)} for arm in arms} for n in budgets}
    return {'study':'MENTRA_V34_ORACLE_CANONICALIZATION_UPPER_BOUND','phase':'development_only',
            'seeds':list(seeds),'budgets':list(budgets),'arms':list(arms),'summary':summary,'sources':sources,'records':records,
            'limitations':['Task-bit selection and family identity are supplied externally, not autonomously discovered',
                'This is an upper bound for learnable canonicalization; no native Transformer updates after source training',
                'Copying previous readout weights does not replay old labeled examples',
                'Globally withheld 16 states per seed were never used for supervised source/target training/validation',
                'No sealed seeds run; not original full breakthrough']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seeds',nargs='*',type=int,default=list(DEV_SEEDS));p.add_argument('--budgets',nargs='*',type=int,default=[16]);args=p.parse_args()
    result=run_dev(tuple(args.seeds),budgets=tuple(args.budgets))
    Path(args.output).write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps(result['summary'],sort_keys=True))
