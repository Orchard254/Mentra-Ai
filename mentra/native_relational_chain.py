"""V39: six-task native neural retention study with newly learned conditional rules.

Synthetic teacher supplies the domain, concepts, task index, and pointer labels.
No natural-language understanding, automatic task discovery, or neural lifelong
learning claim is implied by these experiments.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from hashlib import sha256
import json, math, platform, random, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .model import MentraLM, ModelConfig

CFG = ModelConfig(vocab_size=32, context_size=8, n_layers=1, n_heads=2, d_model=24, dropout=0)
DEV_SEEDS = (59201, 59202, 59203)
FRESH_SEEDS = (59301, 59302, 59303, 59304, 59305)
TASKS = ('AGENT', 'PATIENT', 'NEGATION_SWITCH', 'VERB_SWITCH', 'TEMPORAL_XOR', 'COMPOSED_XOR')
FAMILIES = ('role', 'role', 'conditional', 'conditional', 'compositional', 'compositional')
ARMS = ('frozen_routes', 'plastic_no_replay', 'scratch_independent')
TRAIN_STEPS = 200
BATCH = 32
LR = .012
EVAL_EVERY = 20
THRESHOLD = .95

@dataclass(frozen=True)
class Sentence:
    agent: int
    patient: int
    verb: int
    voice: int
    negative: int
    past: int

    def __post_init__(self):
        if (self.agent not in range(8) or self.patient not in range(8)
            or self.agent == self.patient or self.verb not in range(4)
            or self.voice not in (0,1) or self.negative not in (0,1)
            or self.past not in (0,1)):
            raise ValueError('INVALID_SENTENCE')

    def tokens(self):
        first, second = ((self.agent, self.patient) if self.voice == 0
                         else (self.patient, self.agent))
        return (1, 2+self.voice, 16+first, 24+self.verb, 16+second,
                4+self.negative, 6+self.past, 8)

    def pointer(self, task):
        if task not in range(len(TASKS)):
            raise ValueError('UNKNOWN_TASK')
        if task == 0: choose_agent = True
        elif task == 1: choose_agent = False
        elif task == 2: choose_agent = not bool(self.negative)
        elif task == 3: choose_agent = self.verb % 2 == 0
        elif task == 4: choose_agent = bool(self.negative ^ self.past)
        else: choose_agent = bool((self.verb % 2) ^ self.negative ^ self.past)
        return (0 if self.voice == 0 else 2) if choose_agent else (2 if self.voice == 0 else 0)


def partition(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    offsets = list(range(1,8))
    random.Random(f'MENTRA_V39_PARTITION|{seed}').shuffle(offsets)
    return {'train':offsets[:4], 'val':offsets[4:5], 'test':offsets[5:]}


def examples(seed, part):
    if part not in ('train','val','test'):
        raise ValueError('INVALID_SPLIT')
    offsets = partition(seed)[part]
    pairs = [(agent, (agent + d)%8) for d in offsets for agent in range(8)]
    per_pair = {'train':8, 'val':12, 'test':8}[part]
    rng = random.Random(f'MENTRA_V39_SAMPLES|{seed}|{part}')
    result=[]
    for a,b in pairs:
        choices=[Sentence(a,b,verb,voice,negative,past) for verb,voice,negative,past
                 in product(range(4),range(2),range(2),range(2))]
        rng.shuffle(choices)
        result.extend(choices[:per_pair])
    rng.shuffle(result)
    assert len(result)=={'train':256,'val':96,'test':128}[part]
    return tuple(result)


def tensors(rows,task):
    return (torch.tensor([row.tokens() for row in rows], dtype=torch.long),
            torch.tensor([row.pointer(task) for row in rows], dtype=torch.long))


class RoutedMentra(nn.Module):
    """Native MentraLM Transformer plus a separate 624-value pointer head per skill."""
    def __init__(self,seed):
        super().__init__()
        torch.manual_seed(seed+721)
        self.native=MentraLM(CFG)
        self.adapters=nn.ModuleList()
        self.queries=nn.ParameterList()

    def add_route(self,seed,task):
        torch.manual_seed(seed*101+task+3000)
        d=CFG.d_model
        self.adapters.append(nn.Linear(d,d))
        self.queries.append(nn.Parameter(torch.empty(d).normal_(0,.02)))
        return len(self.adapters)-1

    def route_params(self,route):
        return tuple(self.adapters[route].parameters())+(self.queries[route],)

    def forward(self,x,route):
        if x.dtype != torch.long or x.ndim != 2 or x.shape[1] != 8:
            raise ValueError('INVALID_INPUT')
        if route not in range(len(self.adapters)):
            raise ValueError('UNKNOWN_ROUTE')
        tokens=x.clone();tokens[:,-1]=0  # Query identity hidden from native network.
        positions=torch.arange(8,device=x.device)
        hidden=self.native.final_norm(self.native.blocks(
            self.native.token_embedding(tokens)+self.native.position_embedding(positions)[None]))
        keys=self.adapters[route](hidden[:,2:7,:])
        return (keys*self.queries[route].reshape(1,1,-1)).sum(-1)/math.sqrt(CFG.d_model)


def digest(params):
    h=sha256()
    for p in params:h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def correct(model,dataset,route):
    x,y=dataset
    model.eval()
    return int((model(x,route).argmax(-1)==y).sum().item())


def learn(model,route,train,val,seed,task,steps,train_native):
    if type(steps) is not int or not 1<=steps<=TRAIN_STEPS:
        raise ValueError('INVALID_STEP_BUDGET')
    params=list(model.route_params(route))
    if train_native:params+=list(model.native.parameters())
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=0)
    gen=torch.Generator().manual_seed(seed*1000+task)
    first=None;streak=0
    tx,ty=train
    for step in range(1,steps+1):
        model.train()
        idx=torch.randint(len(ty),(BATCH,),generator=gen)
        loss=F.cross_entropy(model(tx[idx],route),ty[idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step % EVAL_EVERY == 0:
            val_right=correct(model,val,route)
            streak=(streak+1 if val_right>=math.ceil(THRESHOLD*len(val[1])) else 0)
            if streak>=2 and first is None:first=step
    return first, sum(p.numel() for p in params)


def _old_route_digest(model,existing):
    return tuple(digest(model.route_params(i)) for i in range(existing))


def run_seed(seed,steps=TRAIN_STEPS):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    if type(steps) is not int or not 1<=steps<=TRAIN_STEPS:
        raise ValueError('INVALID_STEP_BUDGET')
    torch.set_num_threads(2)
    ex={part:examples(seed,part) for part in ('train','val','test')}
    data={task:{p:tensors(ex[p],task) for p in ex} for task in range(len(TASKS))}
    base=RoutedMentra(seed)
    base.add_route(seed,0)
    start=time.process_time()
    base_first,base_params=learn(base,0,data[0]['train'],data[0]['val'],seed,0,steps,True)
    base_cpu=time.process_time()-start
    base_correct=correct(base,data[0]['test'],0)
    base_hash=digest(base.native.parameters())
    base_route=digest(base.route_params(0))
    outcomes={}
    for arm in ARMS:
        if arm=='scratch_independent':
            current=None
        else:
            import copy
            current=copy.deepcopy(base)
            if arm=='frozen_routes':
                for p in current.native.parameters():p.requires_grad_(False)
            for p in current.route_params(0):p.requires_grad_(False)
        acquired=[];stages=[]
        for task in range(len(TASKS)):
            if task==0 and arm!='scratch_independent':
                model=current;route=0;first=base_first;trainable=base_params;elapsed=0.0
                recorded_steps=steps;is_initial=True
            else:
                is_initial=False
                if arm=='scratch_independent':
                    model=RoutedMentra(seed)
                    route=model.add_route(seed,task)
                else:
                    model=current
                    route=model.add_route(seed,task)
                    for p in model.route_params(route):p.requires_grad_(True)
                previous_hashes=_old_route_digest(model,route) if arm!='scratch_independent' else ()
                start=time.process_time()
                first,trainable=learn(model,route,data[task]['train'],data[task]['val'],seed,task,
                                      steps,arm!='frozen_routes')
                elapsed=time.process_time()-start
                recorded_steps=steps
                if arm!='scratch_independent':
                    assert previous_hashes==_old_route_digest(model,route),'OLD_ROUTE_CHANGED'
                    for p in model.route_params(route):p.requires_grad_(False)
            current_correct=correct(model,data[task]['test'],route)
            acquired.append(current_correct)
            # When scratch is selected, each model disappears at the end of the skill.
            retention=(None if arm=='scratch_independent' else [correct(model,data[j]['test'],j)
                                                                    for j in range(task+1)])
            stages.append({'skill':TASKS[task],'family':FAMILIES[task],
                           'current_test_correct':current_correct,'current_test_possible':128,
                           'validation_correct':correct(model,data[task]['val'],route),
                           'first_stable_95pct_validation_step':first,
                           'effective_optimizer_steps':0 if is_initial and arm!='scratch_independent' else recorded_steps,
                           'optimizer_parameters':trainable,
                           'train_presentations':0 if is_initial and arm!='scratch_independent' else steps*BATCH,
                           'unique_current_train_examples':256,
                           'old_labeled_examples_used_in_later_gradients':0,
                           'retention_test_correct_by_skill':retention,
                           'elapsed_process_cpu':elapsed})
            if arm!='scratch_independent':
                assert digest(model.route_params(0))==base_route
        final=stages[-1]['retention_test_correct_by_skill'] if arm!='scratch_independent' else None
        final_loss=(sum(max(0,a-b) for a,b in zip(acquired,final)) if final is not None else None)
        outcomes[arm]={
            'stages':stages,'acquisition_correct_by_stage':acquired,
            'final_retained_correct_by_stage':final,
            'forgotten_old_correct':final_loss,
            'source_native_frozen':(digest(current.native.parameters())==base_hash) if arm=='frozen_routes' else None,
            'source_route_unchanged':(digest(current.route_params(0))==base_route) if arm!='scratch_independent' else None,
            'final_parameter_count':sum(p.numel() for p in current.parameters()) if arm!='scratch_independent' else None,
            'new_route_training_steps':steps*(len(TASKS)-1) if arm!='scratch_independent' else steps*len(TASKS),
            'new_route_training_presentations':steps*BATCH*(len(TASKS)-1) if arm!='scratch_independent' else steps*BATCH*len(TASKS),
            'train_cpu_seconds':sum(v['elapsed_process_cpu'] for v in stages),
        }
    return {'seed':seed,'source_test_correct':base_correct,'source_test_possible':128,
            'source_mastery_step':base_first,'source_optimizer_steps':steps,
            'source_presentations':steps*BATCH,'source_unique_train_examples':256,
            'source_trainable_parameters':base_params,'source_cpu_seconds':base_cpu,
            'arms':outcomes}


def study(seeds,steps=TRAIN_STEPS):
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_SEEDS')
    records=[run_seed(s,steps) for s in seeds]
    summary={}
    for arm in ARMS:
        summaries=[r['arms'][arm] for r in records]
        summary[arm]={
            'new_skill_test_correct':sum(sum(x['acquisition_correct_by_stage'][1:]) for x in summaries),
            'new_skill_test_possible':128*(len(TASKS)-1)*len(seeds),
            'per_skill_acquisition_correct':[sum(x['acquisition_correct_by_stage'][i] for x in summaries)
                                             for i in range(len(TASKS))],
            'final_retained_old_correct':(None if arm=='scratch_independent' else
                sum(sum(x['final_retained_correct_by_stage'][:-1]) for x in summaries)),
            'forgotten_old_correct':(None if arm=='scratch_independent' else
                sum(x['forgotten_old_correct'] for x in summaries)),
            'optimizer_steps_after_source':sum(x['new_route_training_steps'] for x in summaries),
            'train_presentations_after_source':sum(x['new_route_training_presentations'] for x in summaries)
        }
    return {'study':'MENTRA_V39_NATIVE_SIX_SKILL_CHAIN','seeds':list(seeds),'stages':list(TASKS),
            'families':list(FAMILIES),'records':records,'summary':summary,
            'python':platform.python_version(),'torch':torch.__version__,
            'limitations':['Synthetic human-designed language and current task identity',
              'Only binary pointer choice; not free-form language generation',
              'Six task laws supplied in teacher-only code, not autonomously discovered',
              'Old test labels used for evaluation only, not later gradients',
              'Fresh model weights in scratch are separate, no retained old state']}


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=('dev','fresh'),required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--steps',type=int,default=TRAIN_STEPS)
    args=p.parse_args()
    out=study(DEV_SEEDS if args.phase=='dev' else FRESH_SEEDS,args.steps)
    dest=Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'seeds':out['seeds'],'summary':out['summary']},sort_keys=True))

if __name__=='__main__':main()
