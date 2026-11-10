"""V40: learn factor channels from intervention-pair identity, then reuse for relation tasks.

Training has intervention-ID supervision (which physical edit was applied), not bit
or task-law supervision. Tokens/edits/role labels are synthetic and researcher designed.
The old native MentraLM role source is trained separately and remains frozen.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import copy, json, math, platform, random, time
import torch
from torch import nn
from torch.nn import functional as F
from .native_relational_chain import (CFG, Sentence, TASKS, examples, tensors,
                                      RoutedMentra, learn, correct, digest)

DEV_SEEDS=(60101,60102,60103)
FRESH_SEEDS=(60201,60202,60203,60204,60205)
ARMS=('paired_factors','random_frozen','scrambled_pairs','scratch_joint','oracle_bits')
FACTOR_POSITIONS=(1,3,5,6)
FACTOR_STEPS=240
TASK_STEPS=240
SOURCE_STEPS=200
BATCH=32
FACTOR_BATCH=64
EVAL_EVERY=20
THRESHOLD=.95


def pair_pool(seed, size=512):
    """No task labels; all original actor/patient pairs belong to training split."""
    if seed not in DEV_SEEDS+FRESH_SEEDS or type(size) is not int or size<8 or size%4:
        raise ValueError('BAD_PAIR_POOL')
    train=examples_map(seed,'train')
    rng=random.Random(f'V40_PAIRS|{seed}')
    result=[]
    for _ in range(size//4):
        s=train[rng.randrange(len(train))]
        for action in range(4):
            after=change(s,action)
            result.append((s.tokens(),after.tokens(),change(after,action).tokens(),action))
    rng.shuffle(result)
    return result


def examples_map(seed,part):
    # Remap registered V40 seed onto otherwise identical V39 data-generation recipe.
    # This copy intentionally depends on 8-noun cyclic offsets, not V39 seed whitelist.
    if seed not in DEV_SEEDS+FRESH_SEEDS or part not in ('train','val','test'):
        raise ValueError('INVALID_SEED_SPLIT')
    offsets=list(range(1,8));random.Random(f'MENTRA_V40_PARTITION|{seed}').shuffle(offsets)
    chosen={'train':offsets[:4],'val':offsets[4:5],'test':offsets[5:]}[part]
    pairs=[(a,(a+d)%8) for d in chosen for a in range(8)]
    per_pair={'train':8,'val':12,'test':8}[part]
    from itertools import product
    rng=random.Random(f'MENTRA_V40_SAMPLES|{seed}|{part}')
    out=[]
    for a,b in pairs:
        poss=[Sentence(a,b,v,voice,neg,past) for v,voice,neg,past in product(range(4),range(2),range(2),range(2))]
        rng.shuffle(poss);out.extend(poss[:per_pair])
    rng.shuffle(out)
    return tuple(out)


def change(s,action):
    if action==0:return Sentence(s.agent,s.patient,s.verb,1-s.voice,s.negative,s.past)
    if action==1:return Sentence(s.agent,s.patient,(s.verb+1)%4,s.voice,s.negative,s.past)
    if action==2:return Sentence(s.agent,s.patient,s.verb,s.voice,1-s.negative,s.past)
    if action==3:return Sentence(s.agent,s.patient,s.verb,s.voice,s.negative,1-s.past)
    raise ValueError('UNKNOWN_INTERVENTION')


def raw_tokens(x):
    return x[:,FACTOR_POSITIONS]


class FactorChannels(nn.Module):
    """4-dimensional bottleneck learned without explicit factor-bit targets.

    Each output channel is independently distinguished by intervention ID. 4x8
    learned token features are combined by a learned projection; no teacher
    Boolean formula is exposed to the model.
    """
    def __init__(self,seed):
        super().__init__()
        torch.manual_seed(seed+4000)
        self.emb=nn.Embedding(32,8)
        self.proj=nn.Linear(32,4)

    def forward(self,x):
        if x.dtype!=torch.long or x.ndim!=2 or x.shape[1]!=8:
            raise ValueError('EXPECTED_EIGHT_TOKENS')
        return self.proj(self.emb(raw_tokens(x)).flatten(1)).tanh()


class FactorRule(nn.Module):
    def __init__(self,seed,task,channel):
        super().__init__()
        torch.manual_seed(seed*301+task+7000)
        self.channel=channel
        self.readout=nn.Sequential(nn.Linear(4,32),nn.Tanh(),nn.Linear(32,2))

    def forward(self,x):
        output=self.readout(self.channel(x))
        # Class 0 -> token pointer 0; class 1 -> token pointer 2.
        return output


def labels2(x):
    return (x//2).long()


def rule_accuracy(model,dataset):
    model.eval()
    with torch.no_grad():
        x,y=dataset
        pred=model(x).argmax(-1)
        return int((pred==labels2(y)).sum().item())


def pair_accuracy(factors, pool):
    """Intervention-ID classification accuracy is not factor semantic accuracy."""
    factors.eval()
    with torch.no_grad():
        bx=torch.tensor([q[0] for q in pool],dtype=torch.long)
        ax=torch.tensor([q[1] for q in pool],dtype=torch.long)
        y=torch.tensor([q[3] for q in pool])
        score=(factors(ax)-factors(bx)).abs()
        return int((score.argmax(-1)==y).sum().item())


def pretrain_factors(seed, pool, shuffled=False, steps=FACTOR_STEPS):
    factor=FactorChannels(seed)
    first=first_factor=0
    b=torch.tensor([p[0] for p in pool],dtype=torch.long)
    a=torch.tensor([p[1] for p in pool],dtype=torch.long)
    a2=torch.tensor([p[2] for p in pool],dtype=torch.long)
    actual=torch.tensor([p[3] for p in pool],dtype=torch.long)
    if shuffled:
        rng=random.Random(f'V40_SCRAMBLED_ACTION_LABELS|{seed}')
        random_labels=list(actual.tolist());rng.shuffle(random_labels)
        targets=torch.tensor(random_labels)
    else:targets=actual
    generator=torch.Generator().manual_seed(seed*100+99)
    opt=torch.optim.AdamW(factor.parameters(),lr=.012,weight_decay=.0001)
    for step in range(steps):
        factor.train()
        idx=torch.randint(len(pool),(FACTOR_BATCH,),generator=generator)
        difference=(factor(a[idx])-factor(b[idx])).abs()
        loss=(F.mse_loss(difference,F.one_hot(targets[idx],num_classes=4).float()*1.55)
              +3*F.mse_loss(factor(a2[idx]),factor(b[idx])))
        # Cross-action separation resists the trivial zero-embedding solution.
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return factor,{'pair_training_steps':steps,'pair_presentations':steps*FACTOR_BATCH,
                   'unique_pairs':len(pool),'pair_id_correct_on_training':pair_accuracy(factor,pool),
                   'pair_id_possible':len(pool),
                   'intervention_id_supervised':True,'factor_bit_labels_supplied':False}


def oracle_features(xs):
    # Privileged teacher-only upper bound; deliberately flagged as such.
    return torch.stack(((xs[:,1]==3).float(), (xs[:,3]%2).float(),
                        (xs[:,5]==5).float(),(xs[:,6]==7).float()),dim=1)


class OracleChannels(nn.Module):
    def forward(self,x):return oracle_features(x)


def digest_module(model):
    return digest(model.parameters())


def train_rule(model,train,val,seed,task,steps=TASK_STEPS,train_factor=False):
    gen=torch.Generator().manual_seed(seed*1000+task)
    ps=list(model.readout.parameters())
    if train_factor:ps+=list(model.channel.parameters())
    opt=torch.optim.AdamW(ps,lr=.012,weight_decay=0)
    first=None;streak=0
    tx,ty=train
    for k in range(1,steps+1):
        model.train();idx=torch.randint(len(ty),(BATCH,),generator=gen)
        loss=F.cross_entropy(model(tx[idx]),labels2(ty[idx]))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if k%EVAL_EVERY==0:
            c=rule_accuracy(model,val)
            streak=streak+1 if c>=math.ceil(THRESHOLD*len(val[1])) else 0
            if streak>=2 and first is None:first=k
    return first,sum(p.numel() for p in ps)


def run_seed(seed, source_steps=SOURCE_STEPS,factor_steps=FACTOR_STEPS,task_steps=TASK_STEPS):
    if seed not in DEV_SEEDS+FRESH_SEEDS or min(source_steps,factor_steps,task_steps)<1:
        raise ValueError('INVALID_SEED_OR_STEPS')
    torch.set_num_threads(2)
    ex={part:examples_map(seed,part) for part in ('train','val','test')}
    target={task:{part:tensors(ex[part],task) for part in ex} for task in range(len(TASKS))}
    # Parent native source is actually trained, held fixed across downstream tasks.
    source=RoutedMentra(seed);source.add_route(seed,0)
    t0=time.process_time()
    source_mastery,_=learn(source,0,target[0]['train'],target[0]['val'],seed,0,source_steps,True)
    source_cpu=time.process_time()-t0
    source_old_correct=correct(source,target[0]['test'],0)
    source_native_hash=digest_module(source.native)
    source_route_hash=digest(source.route_params(0))
    pool=pair_pool(seed)
    shared={}
    diagnostics={}
    for arm in ('paired_factors','scrambled_pairs'):
        start=time.process_time()
        factor,details=pretrain_factors(seed,pool,shuffled=(arm=='scrambled_pairs'),steps=factor_steps)
        diagnostics[arm]={**details,'factor_cpu_seconds':time.process_time()-start}
        for p in factor.parameters():p.requires_grad_(False)
        shared[arm]=factor
    random_factor=FactorChannels(seed)
    for p in random_factor.parameters():p.requires_grad_(False)
    shared['random_frozen']=random_factor
    shared['oracle_bits']=OracleChannels()
    outcomes={}
    for arm in ARMS:
        acquired=[];models=[];stages=[]
        shared_hash=digest_module(shared[arm]) if arm!='scratch_joint' and arm!='oracle_bits' else None
        for task in range(len(TASKS)):
            if arm=='scratch_joint':
                channel=FactorChannels(seed*13+task)
                train_factor=True
            else:
                channel=shared[arm]
                train_factor=False
            model=FactorRule(seed,task,channel)
            start=time.process_time()
            first,ps=train_rule(model,target[task]['train'],target[task]['val'],seed,task,task_steps,train_factor)
            elapsed=time.process_time()-start
            c=rule_accuracy(model,target[task]['test'])
            acquired.append(c)
            if arm!='scratch_joint':
                for p in model.readout.parameters():p.requires_grad_(False)
                models.append(model)
                retained=[rule_accuracy(m,target[j]['test']) for j,m in enumerate(models)]
            else:retained=None
            stages.append({'task':TASKS[task],'family':('role' if task<2 else 'conditional' if task<4 else 'compositional'),
                           'current_test_correct':c,'validation_correct':rule_accuracy(model,target[task]['val']),
                           'mastery_first_two_validation_checkpoints':first,
                           'retained_correct_by_task':retained,'optimizer_steps':task_steps,
                           'train_presentations':task_steps*BATCH,'unique_current_train':256,
                           'trainable_parameter_values':ps,'old_labeled_replay':0,'elapsed_cpu_seconds':elapsed})
        final=stages[-1]['retained_correct_by_task'] if arm!='scratch_joint' else None
        if final is not None and arm not in ('oracle_bits',):
            assert digest_module(shared[arm])==shared_hash,'PRETRAINED_FACTORS_MUTATED'
        forgotten=(sum(max(0,a-b) for a,b in zip(acquired,final)) if final is not None else None)
        outcomes[arm]={'stages':stages,'new_test_correct':sum(acquired[1:]),
                       'per_task_correct':acquired,'forgotten_old_correct':forgotten,
                       'old_source_unchanged':digest_module(source.native)==source_native_hash and
                                              digest(source.route_params(0))==source_route_hash,
                       'factor_pretrain':diagnostics.get(arm),
                       'task_steps':6*task_steps,
                       'source_steps_charged':source_steps if arm!='scratch_joint' else 0,
                       'factor_steps_charged':factor_steps if arm in ('paired_factors','scrambled_pairs') else 0}
    return {'seed':seed,'source_old_correct':source_old_correct,'source_first_mastery':source_mastery,
            'source_steps':source_steps,'source_cpu':source_cpu,'source_pretrain_presentations':source_steps*BATCH,
            'arms':outcomes}


def study(seeds,source_steps=SOURCE_STEPS,factor_steps=FACTOR_STEPS,task_steps=TASK_STEPS):
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('BAD_STUDY_SEEDS')
    records=[run_seed(seed,source_steps,factor_steps,task_steps) for seed in seeds]
    summary={arm:{'per_task_correct':[sum(r['arms'][arm]['per_task_correct'][k] for r in records) for k in range(6)],
                  'new_test_correct':sum(r['arms'][arm]['new_test_correct'] for r in records),
                  'forgotten_old_correct':None if arm=='scratch_joint' else sum(r['arms'][arm]['forgotten_old_correct'] for r in records),
                  'stable_mastery_by_task':[sum(r['arms'][arm]['stages'][k]['mastery_first_two_validation_checkpoints'] is not None for r in records) for k in range(6)]}
             for arm in ARMS}
    return {'seeds':list(seeds),'study':'MENTRA_V40_INTERVENTION_IDENTIFIED_FACTOR_TRANSFER',
            'summary':summary,'records':records,
            'runtime':{'python':platform.python_version(),'torch':torch.__version__,'threads':torch.get_num_threads()},
            'limitations':['Intervention IDs supplied; do not call this unsupervised',
                           'All teacher rules supplied only for target generation; no rule formula in training',
                           'Feature positions and number of factor channels engineered',
                           'Old native MentraLM role source frozen separately; new factor model is an auxiliary sidecar',
                           'No old task examples replayed into later task optimizers',
                           'Not free-form natural language or autonomous new skills']}


def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=('dev','fresh'),required=True)
    ap.add_argument('--source-steps',type=int,default=SOURCE_STEPS)
    ap.add_argument('--factor-steps',type=int,default=FACTOR_STEPS)
    ap.add_argument('--task-steps',type=int,default=TASK_STEPS)
    ap.add_argument('--output',required=True);args=ap.parse_args()
    d=study(DEV_SEEDS if args.phase=='dev' else FRESH_SEEDS,args.source_steps,args.factor_steps,args.task_steps)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(d,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'seeds':d['seeds'],'summary':d['summary']},sort_keys=True),flush=True)
if __name__=='__main__':main()
