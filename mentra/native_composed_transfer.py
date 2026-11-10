"""V39b developmental mechanism: learn novel Boolean compositions from frozen native features.

A nonlinear task module sees only native hidden activations for syntactic signals.
No teacher rule/factor labels are supplied; target noun pointer comes from current
skill examples. Unlike plain linear adapter, this module has greater capacity.
"""
from __future__ import annotations
import copy, hashlib, json, math, platform, random, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .native_relational_chain import (
    DEV_SEEDS,FRESH_SEEDS, TASKS, FAMILIES,TRAIN_STEPS, BATCH, LR,EVAL_EVERY, THRESHOLD,
    CFG, RoutedMentra,examples,tensors,learn,correct,digest
)

ARMS=('frozen_composer','scratch_composer')
CONTEXT_POSITIONS=(1,3,5,6)
WIDTH=32

class CompositionalMentra(RoutedMentra):
    def __init__(self,seed):
        super().__init__(seed)
        self.composers=nn.ModuleDict()

    def add_composer(self,seed,task):
        if task not in range(1,len(TASKS)) or str(task) in self.composers:
            raise ValueError('INVALID_NEW_COMPOSER')
        torch.manual_seed(seed*101+task+5000)
        width=CFG.d_model*len(CONTEXT_POSITIONS)
        self.composers[str(task)]=nn.Sequential(
            nn.LayerNorm(width),nn.Linear(width,WIDTH),nn.Tanh(),nn.Linear(WIDTH,2))
        return task

    def compose_params(self,task):return tuple(self.composers[str(task)].parameters())

    def forward(self,x,route):
        if route==0:return super().forward(x,0)
        if str(route) not in self.composers:raise ValueError('UNTRAINED_COMPOSER')
        if x.dtype!=torch.long or x.ndim!=2 or x.shape[1]!=8:raise ValueError('BAD_INPUT')
        xx=x.clone();xx[:,-1]=0
        pos=torch.arange(8,device=x.device)
        native=self.native
        hidden=native.final_norm(native.blocks(native.token_embedding(xx)+native.position_embedding(pos)[None]))
        # Concatenate learned representations; not hand-coded verb/negation bits.
        signals=hidden[:,CONTEXT_POSITIONS,:].reshape(len(xx),-1)
        y=self.composers[str(route)](signals)
        out=torch.full((len(xx),5),-10000.,dtype=y.dtype,device=y.device)
        out[:,0]=y[:,0];out[:,2]=y[:,1]
        return out


def train_composer(model,task,train,val,seed,steps,train_native):
    params=list(model.compose_params(task))
    if train_native:params+=list(model.native.parameters())
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=0)
    gen=torch.Generator().manual_seed(seed*1000+task)
    first=None;streak=0
    tx,ty=train
    for step in range(1,steps+1):
        model.train()
        ids=torch.randint(len(ty),(BATCH,),generator=gen)
        loss=F.cross_entropy(model(tx[ids],task),ty[ids])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%EVAL_EVERY==0:
            v=correct(model,val,task)
            streak=streak+1 if v>=math.ceil(THRESHOLD*len(val[1])) else 0
            if streak>=2 and first is None:first=step
    return first,sum(p.numel() for p in params)


def run_seed(seed,steps=TRAIN_STEPS):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS or type(steps) is not int or not 1<=steps<=TRAIN_STEPS:
        raise ValueError('INVALID_RUN_PARAMETERS')
    torch.set_num_threads(2)
    rows={part:examples(seed,part) for part in ('train','val','test')}
    data={task:{part:tensors(rows[part],task) for part in rows} for task in range(len(TASKS))}
    source=CompositionalMentra(seed);source.add_route(seed,0)
    source_start=time.process_time()
    first_source,source_param_count=learn(source,0,data[0]['train'],data[0]['val'],seed,0,steps,True)
    source_cpu=time.process_time()-source_start
    src_right=correct(source,data[0]['test'],0)
    src_hash=digest(source.native.parameters())
    src_route_hash=digest(source.route_params(0))
    results={}
    for arm in ARMS:
        model=copy.deepcopy(source) if arm=='frozen_composer' else None
        if model:
            for p in model.native.parameters():p.requires_grad_(False)
            for p in model.route_params(0):p.requires_grad_(False)
        prior=[src_right] if arm=='frozen_composer' else []
        stages=[]
        for task in range(1,len(TASKS)):
            if arm=='scratch_composer':
                model=CompositionalMentra(seed)
            model.add_composer(seed,task)
            before=(tuple(digest(model.compose_params(i)) for i in range(1,task)) if arm=='frozen_composer' else ())
            t0=time.process_time()
            mastery,params=train_composer(model,task,data[task]['train'],data[task]['val'],seed,steps,arm=='scratch_composer')
            elapsed=time.process_time()-t0
            test_correct=correct(model,data[task]['test'],task)
            if arm=='frozen_composer':
                assert before==tuple(digest(model.compose_params(i)) for i in range(1,task)), 'FORGOT_MODULE_WEIGHTS'
                assert digest(model.native.parameters())==src_hash,'NATIVE_CHANGED'
                assert digest(model.route_params(0))==src_route_hash,'SOURCE_ROUTE_CHANGED'
                prior.append(test_correct)
                retention=[correct(model,data[j]['test'],j) for j in range(task+1)]
                for p in model.compose_params(task):p.requires_grad_(False)
            else:retention=None
            stages.append({'task':TASKS[task],'task_family':FAMILIES[task],
                           'heldout_correct':test_correct,'heldout_possible':128,
                           'validation_correct':correct(model,data[task]['val'],task),
                           'first_stable_validation_mastery_step':mastery,
                           'retained_by_task':retention,
                           'optimizer_steps':steps,'train_presentations':steps*BATCH,
                           'trainable_parameter_values':params,
                           'no_old_example_gradient_rehearsal':True,
                           'process_cpu_seconds':elapsed})
        final=stages[-1]['retained_by_task'] if arm=='frozen_composer' else None
        forgotten=(sum(max(0,a-b) for a,b in zip(prior,final)) if final is not None else None)
        results[arm]={'stages':stages,'final_retained_by_task':final,'forgotten_old_correct':forgotten,
                      'old_native_hash_unchanged':(digest(model.native.parameters())==src_hash) if arm=='frozen_composer' else None,
                      'old_route_hash_unchanged':(digest(model.route_params(0))==src_route_hash) if arm=='frozen_composer' else None,
                      'source_pretraining_steps_charged':steps if arm=='frozen_composer' else 0,
                      'new_training_steps':steps*5,
                      'new_train_presentations':steps*BATCH*5,
                      'final_parameter_count':sum(p.numel() for p in model.parameters()) if arm=='frozen_composer' else None}
    return {'seed':seed,'source_pretraining_correct':src_right,'source_pretraining_steps':steps,
            'source_pretraining_presentations':steps*BATCH,'source_pretraining_cpu':source_cpu,
            'arms':results}


def study(seeds,steps=TRAIN_STEPS):
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_SEEDS')
    records=[run_seed(seed,steps) for seed in seeds]
    summary={arm:{'per_task_correct':[sum(r['arms'][arm]['stages'][k]['heldout_correct'] for r in records) for k in range(5)],
                  'new_test_correct':sum(sum(s['heldout_correct'] for s in r['arms'][arm]['stages']) for r in records),
                  'new_test_possible':128*5*len(seeds),
                  'forgotten_old_correct':sum(r['arms'][arm]['forgotten_old_correct'] for r in records) if arm=='frozen_composer' else None,
                  'new_optimizer_steps':5*steps*len(seeds),
                  'new_train_presentations':5*steps*BATCH*len(seeds)} for arm in ARMS}
    return {'study':'MENTRA_V39_CONTEXTUAL_COMPOSITION_CAPACITY','seeds':list(seeds),
            'summary':summary,'records':records,'torch':torch.__version__,'python':platform.python_version(),
            'limits':['Task and relevant input positions are researcher-defined',
                      'More parameters per task than V39 linear pointer route',
                      'Frozen source yields structural retention, not fixed capacity',
                      'Same synthetic grammar, teacher-predefined Boolean task rules']}

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('dev','fresh'),required=True)
    p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=TRAIN_STEPS)
    a=p.parse_args()
    data=study(DEV_SEEDS if a.phase=='dev' else FRESH_SEEDS,a.steps)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'seeds':data['seeds'],'summary':data['summary']},sort_keys=True))
if __name__=='__main__':main()
