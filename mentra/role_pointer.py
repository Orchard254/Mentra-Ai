"""V33 developmental neural pointer hypothesis for compositional syntax.

All five skills are open-vocabulary *extraction* questions by design. A shared
native MentraLM Transformer is trained end-to-end; a learned pointer selects
one of five input slots, which is copied as the answer token. The pointer's
copy bias is architectural prior knowledge, NOT learned language semantics.
Existing directed noun combinations are held out from the current task.
"""
from __future__ import annotations
import math
from hashlib import sha256
import random
import time
import torch
from torch import nn
from torch.nn import functional as F
from .compositional_language import (BATCH,CFG,DEV_SEEDS,FRESH_SEEDS,MASTERY_THRESHOLD,
    SKILLS,TRAIN_SENTENCES,VAL_SENTENCES,TEST_SENTENCES,VALIDATE_EVERY,
    encode,generate_examples,OnlineImportance,fingerprint)
from .model import MentraLM

ARMS=('naive','online_consolidation','scratch')
STEPS=240
LR=0.01
IMPORTANCE_SIZE=8
PENALTY_STRENGTH=2.0

class NativePointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model=MentraLM(CFG)
        self.query=nn.Linear(CFG.d_model,CFG.d_model)
        self.key=nn.Linear(CFG.d_model,CFG.d_model)

    def forward(self,tokens):
        if tokens.dtype!=torch.long or tokens.ndim!=2 or tokens.shape[1]!=8:
            raise ValueError('EXPECTED_EIGHT_TOKENS')
        positions=torch.arange(tokens.shape[1],device=tokens.device)
        src=self.language_model
        hidden=src.final_norm(src.blocks(src.token_embedding(tokens)+src.position_embedding(positions)[None]))
        query=self.query(hidden[:,-1,:])
        keys=self.key(hidden[:,2:7,:])
        return (query.unsqueeze(1)*keys).sum(-1)/math.sqrt(CFG.d_model)

    def number_of_parameters(self):return sum(p.numel() for p in self.parameters())


def pointer_targets(xs,ys):
    possible=xs[:,2:7]
    where=possible==ys[:,None]
    if not bool((where.sum(-1)==1).all()):
        raise ValueError('AMBIGUOUS_OR_MISSING_EXTRACTIVE_TARGET')
    return where.long().argmax(-1)


@torch.no_grad()
def score(model, examples,skill):
    model.eval()
    xs,answers=encode(examples,skill)
    ptr=model(xs).argmax(-1)
    predicted=xs[:,2:7].gather(-1,ptr[:,None]).flatten()
    return int((predicted==answers).sum())


def new_model(seed):
    torch.manual_seed(seed+721)
    return NativePointer()


def train_arm(seed,arm,train,val,test,*,steps=STEPS,strength=PENALTY_STRENGTH,stop_when_mastered=False):
    if seed not in DEV_SEEDS+FRESH_SEEDS or type(seed) is not int or arm not in ARMS:
        raise ValueError('UNREGISTERED_ARM_OR_SEED')
    if steps<1 or strength<0:raise ValueError('BAD_TRAINING_SETTINGS')
    torch.set_num_threads(2)
    model=new_model(seed)
    p=model.number_of_parameters()
    protection=OnlineImportance(p) if arm=='online_consolidation' else None
    stages=[]
    for skill in range(5):
        if arm=='scratch':model=new_model(seed)
        xs,answers=encode(train,skill)
        y=pointer_targets(xs,answers)
        opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.0)
        rand=torch.Generator().manual_seed(seed*100+skill)
        started=time.process_time()
        before=fingerprint(model)
        mastered_at=None
        streak=0
        for step in range(1,steps+1):
            model.train()
            ids=torch.randint(len(train),(BATCH,),generator=rand)
            loss=F.cross_entropy(model(xs[ids]),y[ids])
            if protection is not None and protection.count:
                loss=loss+strength*protection.penalty(model)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step%VALIDATE_EVERY==0:
                v=score(model,val,skill)
                streak=streak+1 if v>=math.ceil(MASTERY_THRESHOLD*len(val)) else 0
                if streak>=2 and mastered_at is None:mastered_at=step
                if stop_when_mastered and mastered_at is not None:break
        executed=step
        train_correct=score(model,train,skill)
        val_correct=score(model,val,skill)
        if protection is not None:
            # Stored sensitivity from just-completed task only; no old-task
            # data or labels are retained, then learned importance aggregated.
            xlast=xs[:IMPORTANCE_SIZE]
            lasty=answers[:IMPORTANCE_SIZE]
            ps=tuple(model.parameters())
            cols=[]
            for x,pred in zip(xlast,pointer_targets(xlast,lasty)):
                score_value=model(x.unsqueeze(0))[0,pred]
                g=torch.autograd.grad(score_value,ps)
                cols.append(torch.cat([a.detach().flatten().square() for a in g]))
            fisher=torch.stack(cols).mean(0)
            current=torch.cat([a.detach().flatten() for a in ps])
            protection.importance+=fisher
            protection.weighted_anchor+=fisher*current
            protection.count+=1
        stage={'skill':SKILLS[skill], 'train_correct':train_correct,
               'val_correct':val_correct, 'first_mastery_step':mastered_at,
               'train_steps':executed,'train_label_presentations':executed*BATCH,
               'native_shared_parameters_changed':fingerprint(model)!=before,
               'previous_task_examples_replayed':0,
               'old_labeled_rows_retained':0,
               'train_cpu_seconds':time.process_time()-started,
               'heldout':[]}
        if arm=='scratch':
            stage['heldout'].append({'skill':SKILLS[skill],
                                     'correct':score(model,test,skill),'possible':len(test)})
        else:
            for i in range(skill+1):
                stage['heldout'].append({'skill':SKILLS[i],
                                         'correct':score(model,test,i),'possible':len(test)})
        stages.append(stage)
    acquisition=sum(s['heldout'][-1]['correct'] for s in stages)
    final=sum(v['correct'] for v in (stages[-1]['heldout'] if arm!='scratch'
                                       else [s['heldout'][-1] for s in stages]))
    return {'seed':seed,'arm':arm,'shared_native_model_parameters':p,
            'total_model_parameter_slots':p*(5 if arm=='scratch' else 1),
            'consolidation_floats':protection.stored_floats if protection else 0,
            'acquisition_correct':acquisition,'final_correct':final,
            'net_forgetting':acquisition-final,'final_possible':5*len(test),
            'first_mastery_steps':[s['first_mastery_step'] for s in stages],
            'total_optimizer_steps':sum(s['train_steps'] for s in stages),
            'total_current_label_presentations':sum(s['train_label_presentations'] for s in stages),
            'total_cpu_seconds':sum(s['train_cpu_seconds'] for s in stages),
            'stages':stages, 'older_target_example_replay':0}


def study(seeds,*,steps=STEPS,strength=PENALTY_STRENGTH,arms=ARMS,stop_when_mastered=False):
    if type(seeds) not in (list,tuple) or not seeds or len(set(seeds))!=len(seeds) or any(v not in DEV_SEEDS+FRESH_SEEDS for v in seeds):
        raise ValueError('BAD_SEEDS')
    rows=[]
    for seed in seeds:
        tr=generate_examples(seed,'train',TRAIN_SENTENCES)
        vl=generate_examples(seed,'val',VAL_SENTENCES)
        ts=generate_examples(seed,'test',TEST_SENTENCES)
        for arm in arms:
            rows.append(train_arm(seed,arm,tr,vl,ts,steps=steps,strength=strength,stop_when_mastered=stop_when_mastered))
    return {'study':'MENTRA_V33_SYNTHETIC_LANGUAGE_NATIVE_POINTER',
            'seeds':list(seeds),'step_cap_per_skill':steps,'strength':strength,'stop_when_mastered':stop_when_mastered,
            'rows':rows,
            'summary':{arm:{'final_correct':sum(v['final_correct'] for v in rows if v['arm']==arm),
                            'acquisition_correct':sum(v['acquisition_correct'] for v in rows if v['arm']==arm),
                            'net_forgetting':sum(v['net_forgetting'] for v in rows if v['arm']==arm),
                            'total_training_cpu':sum(v['total_cpu_seconds'] for v in rows if v['arm']==arm)}
                       for arm in arms},
            'limitations':['Explicit task questions and prewired copy-from-input pointer architecture.',
                'Synthetic grammar with only 8 nouns, 4 verbs, two voices and two binary modifiers.',
                'All noun tokens appear in training, but ordered noun pairs are held out.',
                'Native MentraLM transformer shared weights trained, not natural language fluency.',
                'No replay of old target labels in new gradient updates.',
                'Mastery timing is measured, not guaranteed and not an actual stopped budget.']}

class RoutedNativePointer(nn.Module):
    """Native shared transformer with independent tiny attention-query vectors.

    Task identity is an explicit external route, so old query vectors can be
    excluded entirely from future optimizers. Encoder/key parameters remain
    shared and trainable unless the frozen-encoder control is selected.
    """
    def __init__(self):
        super().__init__()
        self.language_model=MentraLM(CFG)
        self.key=nn.Linear(CFG.d_model,CFG.d_model)
        self.task_queries=nn.ParameterList([nn.Parameter(torch.empty(CFG.d_model).normal_(0,0.02))
                                            for _ in SKILLS])

    def shared_params(self):
        return tuple(self.language_model.parameters())+tuple(self.key.parameters())

    def forward(self,tokens,skill):
        if tokens.dtype!=torch.long or tokens.ndim!=2 or tokens.shape[1]!=8 or skill not in range(5):
            raise ValueError('BAD_ROUTED_POINTER_INPUT')
        # The explicit query is in a distinct small route, NOT leaked as a
        # task-specific token seen by the shared native Transformer.
        common=tokens.clone();common[:,-1]=0
        positions=torch.arange(common.shape[1],device=common.device)
        native=self.language_model
        hidden=native.final_norm(native.blocks(
            native.token_embedding(common)+native.position_embedding(positions)[None]))
        keys=self.key(hidden[:,2:7,:])
        return (keys*self.task_queries[skill].view(1,1,-1)).sum(-1)/math.sqrt(CFG.d_model)

    def shared_flat(self):
        return torch.cat([p.reshape(-1) for p in self.shared_params()])

    def shared_count(self):
        return sum(p.numel() for p in self.shared_params())

    def total_count(self):
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def routed_score(model,examples,skill):
    model.eval()
    xs,answers=encode(examples,skill)
    ptr=model(xs,skill).argmax(-1)
    predicted=xs[:,2:7].gather(-1,ptr[:,None]).flatten()
    return int((predicted==answers).sum())


def _routed_model(seed):
    torch.manual_seed(seed+721)
    return RoutedNativePointer()


def train_routed(seed,arm,train,val,test,*,steps=STEPS,strength=10.0,stop_when_mastered=False):
    if seed not in DEV_SEEDS+FRESH_SEEDS or type(seed) is not int:
        raise ValueError('BAD_SEED')
    if arm not in ('routed_naive','routed_ewc','routed_frozen','routed_independent'):
        raise ValueError('BAD_ROUTED_ARM')
    torch.set_num_threads(2)
    model=_routed_model(seed)
    shared=model.shared_params()
    p=model.shared_count()
    consolidate=OnlineImportance(p) if arm=='routed_ewc' else None
    stages=[];query_hashes=[]
    for skill in range(5):
        if arm=='routed_independent':
            model=_routed_model(seed)
            shared=model.shared_params()
        xs,answers=encode(train,skill)
        y=pointer_targets(xs,answers)
        # Naive/ewc always train shared weights; frozen and independent match
        # the parameter budget of the same architecture, not deployment cost.
        train_shared=(arm!='routed_frozen' or skill==0)
        optimizer_params=([*shared] if train_shared else [])+[model.task_queries[skill]]
        optimizer=torch.optim.AdamW(optimizer_params,lr=LR,weight_decay=0.0)
        generator=torch.Generator().manual_seed(seed*100+skill)
        before=torch.cat([p.detach().flatten() for p in shared])
        start=time.process_time()
        mastered=None;streak=0
        for step in range(1,steps+1):
            model.train()
            ix=torch.randint(len(train),(BATCH,),generator=generator)
            loss=F.cross_entropy(model(xs[ix],skill),y[ix])
            if consolidate and consolidate.count:
                current=model.shared_flat()
                center=consolidate.weighted_anchor/consolidate.importance.clamp_min(1e-8)
                loss=loss+strength*(consolidate.importance*(current-center).square()).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step%VALIDATE_EVERY==0:
                v=routed_score(model,val,skill)
                streak=streak+1 if v>=math.ceil(MASTERY_THRESHOLD*len(val)) else 0
                if streak>=2 and mastered is None:mastered=step
                if stop_when_mastered and mastered is not None:break
        steps_run=step
        current_train=routed_score(model,train,skill)
        current_val=routed_score(model,val,skill)
        if consolidate:
            ps=shared
            cols=[]
            yy=pointer_targets(xs[:IMPORTANCE_SIZE],answers[:IMPORTANCE_SIZE])
            for x,position in zip(xs[:IMPORTANCE_SIZE],yy):
                logit=model(x.unsqueeze(0),skill)[0,position]
                grads=torch.autograd.grad(logit,ps)
                cols.append(torch.cat([g.detach().flatten().square() for g in grads]))
            fisher=torch.stack(cols).mean(0)
            current=torch.cat([p.detach().flatten() for p in ps])
            consolidate.importance+=fisher
            consolidate.weighted_anchor+=fisher*current
            consolidate.count+=1
        after=torch.cat([p.detach().flatten() for p in shared])
        moved=float(torch.linalg.vector_norm(after-before))
        unchanged=all(sha256(model.task_queries[i].detach().cpu().numpy().tobytes()).hexdigest()==h
                      for i,h in enumerate(query_hashes)) if arm!='routed_independent' else True
        query_hashes.append(sha256(model.task_queries[skill].detach().cpu().numpy().tobytes()).hexdigest())
        observations=[]
        for older in range(skill+1) if arm!='routed_independent' else (skill,):
            observations.append({'skill':SKILLS[older],
                                 'correct':routed_score(model,test,older),
                                 'possible':len(test)})
        stages.append({'after_skill':SKILLS[skill],'train_correct':current_train,
                       'val_correct':current_val,'first_mastery_step':mastered,
                       'optimizer_steps':steps_run,'label_presentations':steps_run*BATCH,
                       'shared_movement_l2':moved,'prior_query_vectors_unchanged':unchanged,
                       'old_label_rows_replayed':0,'cpu_train_seconds':time.process_time()-start,
                       'heldout':observations})
    return {'seed':seed,'arm':arm,'shared_native_transformer_params':p,
            'total_instantiated_params':model.total_count()*(5 if arm=='routed_independent' else 1),
            'stored_importance_floats':consolidate.stored_floats if consolidate else 0,
            'acquisition_correct':sum(r['heldout'][-1]['correct'] for r in stages),
            'final_correct':sum(v['correct'] for v in stages[-1]['heldout']) if arm!='routed_independent' else sum(r['heldout'][-1]['correct'] for r in stages),
            'final_possible':5*len(test),'total_steps':sum(r['optimizer_steps'] for r in stages),
            'total_label_presentations':sum(r['label_presentations'] for r in stages),
            'stages':stages,'all_old_queries_unchanged':all(r['prior_query_vectors_unchanged'] for r in stages),
            'shared_updated_every_later_skill':all(r['shared_movement_l2']>1e-7 for r in stages[1:]) if arm in ('routed_naive','routed_ewc') else False,
            'previous_labeled_examples_replayed':0}

class SkillAdapterPointer(nn.Module):
    """Native shared transformer plus one *trainable* private key/readout route.

    This exposes the memory tradeoff honestly: private adapters grow linearly
    per skill; a frozen native base after task 1 trivially prevents forgetting
    but does not provide lifelong shared-weight learning. New task gradients
    cannot update an earlier adapter.
    """
    def __init__(self):
        super().__init__()
        self.language_model=MentraLM(CFG)
        self.adapters=nn.ModuleList([nn.Linear(CFG.d_model,CFG.d_model) for _ in SKILLS])
        self.queries=nn.ParameterList([nn.Parameter(torch.empty(CFG.d_model).normal_(0,0.02))
                                       for _ in SKILLS])

    def shared_params(self):return tuple(self.language_model.parameters())

    def private_params(self,skill):
        return tuple(self.adapters[skill].parameters())+(self.queries[skill],)

    def forward(self,x,skill):
        if x.dtype!=torch.long or x.ndim!=2 or x.shape[1]!=8 or skill not in range(5):
            raise ValueError('BAD_ADAPTER_INPUT')
        tokens=x.clone();tokens[:,-1]=0
        m=self.language_model
        positions=torch.arange(tokens.shape[1],device=tokens.device)
        h=m.final_norm(m.blocks(m.token_embedding(tokens)+m.position_embedding(positions)[None]))
        keys=self.adapters[skill](h[:,2:7,:])
        q=self.queries[skill]
        return (keys*q.view(1,1,-1)).sum(-1)/math.sqrt(CFG.d_model)


def adapter_score(m,examples,skill):
    with torch.no_grad():
        m.eval()
        x,y=encode(examples,skill)
        pos=m(x,skill).argmax(-1)
        return int((x[:,2:7].gather(-1,pos[:,None]).flatten()==y).sum())


def train_adapter(seed,arm,train,val,test,*,steps=STEPS,stop_when_mastered=False):
    if seed not in DEV_SEEDS+FRESH_SEEDS or type(seed) is not int or arm not in ('adapter_frozen','adapter_shared'):
        raise ValueError('BAD_ADAPTER_ARM')
    torch.set_num_threads(2)
    torch.manual_seed(seed+721)
    model=SkillAdapterPointer()
    shared=model.shared_params()
    stages=[];old_private_hashes=[]
    for skill in range(5):
        trainx,trainlabels=encode(train,skill)
        y=pointer_targets(trainx,trainlabels)
        current_private=model.private_params(skill)
        optimize=([*shared] if skill==0 or arm=='adapter_shared' else [])+list(current_private)
        opt=torch.optim.AdamW(optimize,lr=LR,weight_decay=0.)
        generator=torch.Generator().manual_seed(seed*100+skill)
        shared_before=torch.cat([p.detach().flatten() for p in shared])
        start=time.process_time();streak=0;mastered=None
        for step in range(1,steps+1):
            model.train()
            ix=torch.randint(len(train),(BATCH,),generator=generator)
            loss=F.cross_entropy(model(trainx[ix],skill),y[ix])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step%VALIDATE_EVERY==0:
                sc=adapter_score(model,val,skill)
                streak=streak+1 if sc>=math.ceil(MASTERY_THRESHOLD*len(val)) else 0
                if streak>=2 and mastered is None:mastered=step
                if stop_when_mastered and mastered is not None:break
        def param_sha(params):
            d=sha256()
            for p in params:d.update(p.detach().cpu().contiguous().numpy().tobytes())
            return d.hexdigest()
        prior_stable=all(param_sha(model.private_params(i))==h for i,h in enumerate(old_private_hashes))
        old_private_hashes.append(param_sha(current_private))
        shared_after=torch.cat([p.detach().flatten() for p in shared])
        movement=float(torch.linalg.vector_norm(shared_after-shared_before))
        observations=[{'skill':SKILLS[i],'correct':adapter_score(model,test,i),
                       'possible':len(test)} for i in range(skill+1)]
        stages.append({'after_skill':SKILLS[skill],'old_private_routes_unchanged':prior_stable,
                       'shared_weight_movement':movement,'train_correct':adapter_score(model,train,skill),
                       'val_correct':adapter_score(model,val,skill),'first_mastery_step':mastered,
                       'steps':step,'labels_used':step*BATCH,'no_prior_labels_replayed':True,
                       'cpu_seconds':time.process_time()-start,'heldout':observations})
    acquisition=sum(v['heldout'][-1]['correct'] for v in stages)
    return {'seed':seed,'arm':arm,'acquisition_correct':acquisition,
            'final_correct':sum(v['correct'] for v in stages[-1]['heldout']),
            'final_possible':len(test)*5,'forgotten':acquisition-sum(v['correct'] for v in stages[-1]['heldout']),
            'source_shared_params':sum(p.numel() for p in shared),
            'total_allocated_params':sum(p.numel() for p in model.parameters()),
            'private_parameters_per_task':sum(p.numel() for p in model.private_params(0)),
            'steps_total':sum(v['steps'] for v in stages),
            'label_presentations_total':sum(v['labels_used'] for v in stages),
            'old_private_route_hashes_stable':all(v['old_private_routes_unchanged'] for v in stages),
            'shared_updated_after_first':all(v['shared_weight_movement']>1e-8 for v in stages[1:]),
            'stages':stages}
