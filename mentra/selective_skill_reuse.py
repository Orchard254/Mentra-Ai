"""V34: teacher-blind current-label verification to reuse frozen neural skill routes.

Not automatic language understanding: an existing task-specific pointer is selected
by new task supervised labels, and the native Transformer is frozen after task 1.
Existing adapter weights remain intact. Skills use externally supplied task IDs.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import math
import random
import time
import torch
from torch import nn
from torch.nn import functional as F
from .compositional_language import (Sentence,SKILLS,CFG,TRAIN_SENTENCES,VAL_SENTENCES,
    TEST_SENTENCES,BATCH,LR,VALIDATE_EVERY,MASTERY_THRESHOLD,N_NOUNS,NOUN_BASE)
from .model import MentraLM

DEV_SEEDS=(56301,56302,56303)
FRESH_SEEDS=(56401,56402,56403,56404,56405)
TASKS=('AGENT','PATIENT','ACTION','POLARITY','TENSE','AGENT_ALIAS','FIRST_NOUN',
       'ACTION_ALIAS','SECOND_NOUN','TENSE_ALIAS','PATIENT_ALIAS')
MEANINGS=('AGENT','PATIENT','ACTION','POLARITY','TENSE','AGENT','FIRST_NOUN',
          'ACTION','SECOND_NOUN','TENSE','PATIENT')
ARMS=('selective','always_new','oracle')
TRAIN_STEPS=240
REUSE_MIN_FRAC=0.96
ALIAS_MARKER={5:28,7:29,9:30,10:31}


def pair_partition(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    offsets=list(range(1,N_NOUNS))
    random.Random(f'MENTRA_V34_OFFSETS|{seed}').shuffle(offsets)
    maker=lambda group:tuple((a,(a+d)%N_NOUNS) for d in group for a in range(N_NOUNS))
    return {'train':maker(offsets[:4]),'val':maker(offsets[4:5]),
            'test':maker(offsets[5:]),'teacher_used':False}


def examples(seed,split_name,count):
    if split_name not in ('train','val','test') or type(count) is not int or count<1:
        raise ValueError('INVALID_SPLIT')
    pairs=pair_partition(seed)[split_name]
    if count%len(pairs):raise ValueError('UNBALANCED_SAMPLE_COUNT')
    k=count//len(pairs)
    rng=random.Random(f'MENTRA_V34_SAMPLES|{seed}|{split_name}')
    out=[]
    for a,b in pairs:
        choices=[Sentence(a,b,v,voice,neg,past) for v,voice,neg,past
                 in product(range(4),range(2),range(2),range(2))]
        rng.shuffle(choices)
        out.extend(choices[:k])
    rng.shuffle(out)
    return tuple(out)


def answer_of(sentence,stage):
    if type(stage) is not int or stage not in range(len(TASKS)):
        raise ValueError('UNKNOWN_STAGE')
    meaning=MEANINGS[stage]
    if meaning in SKILLS:
        return sentence.answer(SKILLS.index(meaning))
    first,second=(sentence.agent,sentence.patient) if sentence.voice==0 else (sentence.patient,sentence.agent)
    return NOUN_BASE+(first if meaning=='FIRST_NOUN' else second)


def encode_stage(sentences,stage):
    if not sentences:raise ValueError('EMPTY_SENTENCES')
    base=SKILLS.index(MEANINGS[stage]) if MEANINGS[stage] in SKILLS else 0
    x=torch.tensor([s.tokens(base) for s in sentences],dtype=torch.long)
    if stage in ALIAS_MARKER:x[:,-1]=ALIAS_MARKER[stage]
    y=torch.tensor([answer_of(s,stage) for s in sentences],dtype=torch.long)
    # Teacher answer appears at exactly one of five permitted pointer positions.
    if not bool(((x[:,2:7]==y[:,None]).sum(-1)==1).all()):
        raise ValueError('INVALID_POINTER_TARGET')
    return x,(x[:,2:7]==y[:,None]).long().argmax(-1),y


def digest(tensors):
    h=sha256()
    for p in tensors:h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class GrowingPointer(nn.Module):
    """Pretrained native base with frozen 624-param routes after each skill."""
    def __init__(self,seed):
        super().__init__()
        torch.manual_seed(seed+721)
        self.language_model=MentraLM(CFG)
        self.adapters=nn.ModuleList()
        self.queries=nn.ParameterList()

    def add_route(self,seed,stage):
        # Independently seeded initialization; no label or teacher info.
        torch.manual_seed(seed*101+stage+3000)
        self.adapters.append(nn.Linear(CFG.d_model,CFG.d_model))
        self.queries.append(nn.Parameter(torch.empty(CFG.d_model).normal_(0,.02)))
        return len(self.adapters)-1

    def route_params(self,route):return tuple(self.adapters[route].parameters())+(self.queries[route],)

    def forward(self,x,route):
        if x.dtype!=torch.long or x.ndim!=2 or x.shape[1]!=8 or route not in range(len(self.adapters)):
            raise ValueError('INVALID_POINTER_QUERY')
        tokens=x.clone();tokens[:,-1]=0
        native=self.language_model
        positions=torch.arange(tokens.shape[1],device=tokens.device)
        hidden=native.final_norm(native.blocks(native.token_embedding(tokens)+native.position_embedding(positions)[None]))
        keys=self.adapters[route](hidden[:,2:7,:])
        return (keys*self.queries[route].reshape(1,1,-1)).sum(-1)/math.sqrt(CFG.d_model)

    def parameter_count(self):return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def correctness(model,x,y,route):
    model.eval()
    return int((model(x,route).argmax(-1)==y).sum())


def find_reusable(model,train_x,train_y,val_x,val_y,threshold):
    """No teacher task semantics: 100% route scores come from current labels."""
    possible=[]
    for route in range(len(model.adapters)):
        train_n=correctness(model,train_x,train_y,route)
        val_n=correctness(model,val_x,val_y,route)
        if train_n>=math.ceil(threshold*len(train_y)) and val_n>=math.ceil(threshold*len(val_y)):
            possible.append((train_n+val_n,route,train_n,val_n))
    if not possible:return None,()
    possible.sort(key=lambda z:(-z[0],z[1]))
    return possible[0][1],tuple(possible)



@torch.no_grad()
def novel_surface_probes(model,sentences,stage,route):
    """Evaluation-only lexical/voice changes; no additional supervision.

    28–31 are not ever embedded as noun-position tokens during optimization;
    they only occur as ignored query markers on some alias tasks. Voice token
    13 is likewise never trained. This checks pointer positional robustness,
    not comprehension of genuinely new words or an invented syntax grammar.
    """
    if MEANINGS[stage] not in ('AGENT','PATIENT','FIRST_NOUN','SECOND_NOUN'):
        return None
    x,y,_=encode_stage(sentences,stage)
    nouns=x.clone()
    for index in range(len(nouns)):
        nouns[index,2]=28+(index%2)
        nouns[index,4]=30+(index%2)
    voice=x.clone()
    voice[voice[:,1]==3,1]=13
    return {'unseen_noun_ids_correct':correctness(model,nouns,y,route),
            'unseen_voice_marker_correct':correctness(model,voice,y,route),
            'possible':len(y),
            'novel_noun_ids':[28,29,30,31],
            'novel_voice_marker':13,
            'labels_used_for_training_or_route_selection':0}


def run_seed(seed,arm,*,step_cap=TRAIN_STEPS,threshold=REUSE_MIN_FRAC):
    if seed not in DEV_SEEDS+FRESH_SEEDS or arm not in ARMS or type(step_cap) is not int or step_cap<1 or not (0<threshold<=1):
        raise ValueError('INVALID_STUDY_REQUEST')
    torch.set_num_threads(2)
    datasets={mode:examples(seed,mode,n) for mode,n in
              (('train',TRAIN_SENTENCES),('val',VAL_SENTENCES),('test',TEST_SENTENCES))}
    model=GrowingPointer(seed)
    assigned={};route_meaning={};frozen_hashes=[];rows=[]
    base_frozen_hash=None
    for stage in range(len(TASKS)):
        stage_started=time.process_time()
        trainx,trainy,_=encode_stage(datasets['train'],stage)
        valx,valy,_=encode_stage(datasets['val'],stage)
        testx,testy,_=encode_stage(datasets['test'],stage)
        checked=len(trainy)+len(valy)
        chosen=None;matches=()
        if stage and arm!='always_new':
            if arm=='oracle':
                for idx,meaning in route_meaning.items():
                    if meaning==MEANINGS[stage]:chosen=idx;break
            else:chosen,matches=find_reusable(model,trainx,trainy,valx,valy,threshold)
        reused=chosen is not None
        if reused:
            route=chosen;steps=0;mastered_at=None
        else:
            route=model.add_route(seed,stage)
            route_meaning[route]=MEANINGS[stage]
            optimize=list(model.route_params(route))
            if stage==0:optimize+=list(model.language_model.parameters())
            optimizer=torch.optim.AdamW(optimize,lr=LR,weight_decay=0.)
            rng=torch.Generator().manual_seed(seed*100+stage)
            streak=0;mastered_at=None
            for step in range(1,step_cap+1):
                ix=torch.randint(len(trainy),(BATCH,),generator=rng)
                loss=F.cross_entropy(model(trainx[ix],route),trainy[ix])
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
                if step%VALIDATE_EVERY==0:
                    value=correctness(model,valx,valy,route)
                    streak=streak+1 if value>=math.ceil(MASTERY_THRESHOLD*len(valy)) else 0
                    if streak>=2 and mastered_at is None:mastered_at=step
            steps=step
        assigned[stage]=route
        # Old skill adapters never enter any later gradient optimizer.
        stable=all(digest(model.route_params(i))==h for i,h in enumerate(frozen_hashes))
        if not reused:frozen_hashes.append(digest(model.route_params(route)))
        if stage==0:base_frozen_hash=digest(model.language_model.parameters())
        base_stable=digest(model.language_model.parameters())==base_frozen_hash
        train_correct=correctness(model,trainx,trainy,route)
        val_correct=correctness(model,valx,valy,route)
        last=[]
        for old in range(stage+1):
            oldx,oldy,_=encode_stage(datasets['test'],old)
            last.append({'stage':old,'task':TASKS[old],'correct':correctness(model,oldx,oldy,assigned[old]),
                         'possible':len(oldy)})
        rows.append({'stage':stage,'task':TASKS[stage],'meaning_for_audit_only':MEANINGS[stage],
                     'assigned_route':route,'reused':reused,'reuse_candidates':len(matches),
                     'reuse_correct_meaning':(not reused or route_meaning[route]==MEANINGS[stage]),
                     'train_correct':train_correct,'val_correct':val_correct,
                     'mastery_step':mastered_at,'optimizer_steps':steps,
                     'train_label_presentations':steps*BATCH,
                     'verification_unique_labels':checked,'test_truth_used_for_routing':False,
                     'old_example_rows_replayed':0,'old_routes_stable':stable,
                     'base_frozen_after_first':base_stable,'cpu_seconds':time.process_time()-stage_started,
                     'heldout':last})
    final=rows[-1]['heldout']
    probes={TASKS[stage]:novel_surface_probes(model,datasets['test'],stage,assigned[stage])
            for stage in range(len(TASKS)) if MEANINGS[stage] in ('AGENT','PATIENT','FIRST_NOUN','SECOND_NOUN')}
    # Negative control: current labeled evidence says AGENT, but the unseen
    # future request secretly switches to FIRST_NOUN. No current-label-only
    # router can distinguish this from an unchanged AGENT task. Never train
    # or route on the future labels below; they are evaluation-only.
    masked_trainx,masked_trainy,_=encode_stage(datasets['train'],0)
    masked_valx,masked_valy,_=encode_stage(datasets['val'],0)
    shift_route,_=find_reusable(model,masked_trainx,masked_trainy,masked_valx,masked_valy,threshold)
    future_x,future_y,_=encode_stage(datasets['test'],6)
    shifted_correct=correctness(model,future_x,future_y,shift_route) if shift_route is not None else 0
    coherent_shift={'selected_route':shift_route,'has_confident_reuse':shift_route is not None,
                    'correct_after_unobserved_truth_shift':shifted_correct,
                    'possible':len(future_y),
                    'used_future_labels_for_routing':False,
                    'visible_evidence_identical_to_agent':True}
    acquisition=sum(r['heldout'][-1]['correct'] for r in rows)
    final_correct=sum(v['correct'] for v in final)
    return {'seed':seed,'arm':arm,'stages':rows,'acquisition_correct':acquisition,
            'final_correct':final_correct,'final_possible':len(TASKS)*len(datasets['test']),
            'net_forgetting':acquisition-final_correct,'allocated_routes':len(model.adapters),
            'model_parameter_count':model.parameter_count(),
            'steps':sum(r['optimizer_steps'] for r in rows),
            'label_presentations':sum(r['train_label_presentations'] for r in rows),
            'verification_label_checks':sum(r['verification_unique_labels'] for r in rows),
            'reused':sum(r['reused'] for r in rows),
            'false_reuse':sum(r['reused'] and not r['reuse_correct_meaning'] for r in rows),
            'old_route_digests_stable':all(r['old_routes_stable'] for r in rows),
            'base_frozen_after_first':all(r['base_frozen_after_first'] for r in rows),
            'full_cpu_seconds':sum(r['cpu_seconds'] for r in rows),
            'surface_ood_diagnostics':probes,
            'coherent_unobserved_shift':coherent_shift}


def study(seeds,arms=ARMS,*,step_cap=TRAIN_STEPS,threshold=REUSE_MIN_FRAC):
    if type(seeds) not in (tuple,list) or not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_SEEDS')
    records=[]
    for seed in seeds:
        for arm in arms:
            records.append(run_seed(seed,arm,step_cap=step_cap,threshold=threshold))
    summary={}
    for arm in arms:
        data=[r for r in records if r['arm']==arm]
        summary[arm]={key:sum(r[key] for r in data) for key in ('acquisition_correct','final_correct',
            'net_forgetting','allocated_routes','steps','label_presentations','verification_label_checks',
            'reused','false_reuse','full_cpu_seconds')}
        summary[arm]['seed_count']=len(data)
    return {'study':'MENTRA_V34_BLIND_SKILL_REUSE','seeds':list(seeds),
            'task_sequence':list(TASKS),'threshold':threshold,'step_cap':step_cap,
            'arms':list(arms),'records':records,'summary':summary,
            'limitations':['Synthetic extraction grammar, fixed known tokens and hand-provided task marker.',
                'Teacher current-task labels determine equivalence: no autonomous language meaning.',
                'Frozen native transformer after task one; does not solve shared-weight plasticity.',
                'Labels used for route verification are current task train and validation labels.',
                'No new vocabulary embeddings or unseen grammar constructions tested.',
                'No earlier labeled task replay in new-task optimizer.']}

if __name__=='__main__':
    import argparse,json,pathlib
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=('development','fresh'),required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--step-cap',type=int,default=TRAIN_STEPS)
    args=p.parse_args()
    seeds=DEV_SEEDS if args.phase=='development' else FRESH_SEEDS
    result=study(seeds,step_cap=args.step_cap)
    out=pathlib.Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'seeds':result['seeds'],'summary':result['summary']},sort_keys=True))
