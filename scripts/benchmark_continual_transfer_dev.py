"""Development-only real native MentraLM role transfer benchmark.

No official V0.3 weights are present; the base is independently pre-trained
on TRAINING sentences only. It is shared across all three comparison arms.
Tests active/passive actor/recipient role binding on novel combinations.
Original test split is evaluated AFTER training; never used for selection.
This is not an autonomous language understanding benchmark.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import platform
import random
import time
from dataclasses import asdict
from pathlib import Path
import torch
from mentra.continual import ContinualMentra,Example,train_current,generative_accuracy,parameter_digest
from mentra.model import MentraLM,ModelConfig
from mentra.tokenizer import ByteTokenizer

PEOPLE=('Asha','Omar','Mira','Liam','Ruth','Zane','Nora','Tina','Faye','Ivan')
VERBS=(('helps','helped'),('calls','called'),('guides','guided'),('thanks','thanked'))
DEV_SEEDS=(722,723)
SOURCE_STEPS=500
SKILL_STEPS=350
BATCH_SIZE=16
RANK=8
READOUT_RANK=16


def dataset(seed):
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValueError('DEVELOPMENT_SEEDS_ONLY')
    entries=[]
    for actor in PEOPLE:
        for recipient in PEOPLE:
            if actor==recipient:continue
            for verb,past in VERBS:
                for voice in ('active','passive'):
                    sentence=(f'{actor} {verb} {recipient}.' if voice=='active'
                              else f'{recipient} is {past} by {actor}.')
                    entries.append((sentence,actor,recipient,voice))
    random.Random(seed).shuffle(entries)
    out={k:[] for k in ('train','val','test')}
    for i,(sentence,actor,recipient,voice) in enumerate(entries):
        part=('train' if i%10<7 else 'val' if i%10==7 else 'test')
        out[part].append({'sentence':sentence,'voice':voice,
                          'actor':Example(sentence+' Who acts? ',actor),
                          'recipient':Example(sentence+' Who receives? ',recipient)})
    # Reject leak across entire sentences, not only question strings.
    seen=[{r['sentence'] for r in out[part]} for part in ('train','val','test')]
    if seen[0]&seen[1] or seen[0]&seen[2] or seen[1]&seen[2]:
        raise AssertionError('SOURCE_SENTENCE_LEAK')
    return out


def source_lm(rows,seed,*,source_steps=SOURCE_STEPS):
    torch.manual_seed(seed*7)
    cfg=ModelConfig(context_size=88,n_layers=2,n_heads=4,d_model=48)
    base=MentraLM(cfg)
    txt='\n'.join(row['sentence'] for row in rows)*3
    raw=torch.tensor(list(txt.encode('utf-8')),dtype=torch.long)
    g=torch.Generator().manual_seed(seed*17)
    opt=torch.optim.AdamW(base.parameters(),lr=.002)
    start=time.process_time()
    for step in range(source_steps):
        inds=torch.randint(len(raw)-cfg.context_size-1,(24,),generator=g)
        x=torch.stack([raw[int(j):int(j)+cfg.context_size] for j in inds])
        y=torch.stack([raw[int(j)+1:int(j)+cfg.context_size+1] for j in inds])
        _,loss=base(x,y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    sec=time.process_time()-start
    base.eval()
    return base,{'source_steps':source_steps,'source_training_batch':24,
                 'source_unsupervised_byte_presentations':source_steps*24*cfg.context_size,
                 'source_training_cpu_seconds':round(sec,3),
                 'source_native_sha256':parameter_digest(base.parameters()),
                 'source_train_sentence_count':len(rows),
                 'trained_on_test_or_val_sentences':False}


@torch.no_grad()
def batch_greedy(model,skill,examples,max_bytes=12):
    """Same deterministic next-byte argmax as complete(), grouped by prompt length."""
    tokenizer=ByteTokenizer()
    groups={}
    for i,row in enumerate(examples):
        tokens=tokenizer.encode(row.prompt)
        if not 0<len(tokens)<model.native.cfg.context_size:
            raise ValueError('PROMPT_EXCEEDS_CONTEXT')
        groups.setdefault(len(tokens),[]).append((i,tokens))
    result=[None]*len(examples)
    was_training=model.training
    model.eval()
    try:
        for _,items in groups.items():
            ids=torch.tensor([t for _,t in items],dtype=torch.long)
            done=[False]*len(items)
            generated=[[] for _ in items]
            for step in range(max_bytes):
                logits=model(ids[:,-model.native.cfg.context_size:],skill)
                next_tokens=logits[:,-1].argmax(-1).tolist()
                for j,code in enumerate(next_tokens):
                    if done[j]:continue
                    if code==10:done[j]=True
                    else:generated[j].append(code)
                if all(done):break
                ids=torch.cat((ids,torch.tensor(next_tokens,dtype=torch.long).unsqueeze(1)),dim=1)
            for j,(idx,_) in enumerate(items):result[idx]=tokenizer.decode(generated[j])
    finally:
        model.train(was_training)
    return result


def evaluate_roles(model,part,*,old=True):
    rows=tuple(row['actor' if old else 'recipient'] for row in part)
    preds=batch_greedy(model,'actor' if old else 'recipient',rows,max_bytes=12)
    right=sum(pred==r.answer for pred,r in zip(preds,rows))
    overall={'right':right,'total':len(rows),'exact_match':right/len(rows)}
    by_voice={}
    for voice in ('active','passive'):
        matched=[(r,pred) for r,pred,item in zip(rows,preds,part) if item['voice']==voice]
        n=sum(pred==r.answer for r,pred in matched)
        by_voice[voice]={'right':n,'total':len(matched),'exact_match':n/len(matched)}
    return {'overall':overall,'by_voice':by_voice}


def study_seed(seed):
    print('BEGIN', seed, flush=True)
    data=dataset(seed)
    base,src=source_lm(data['train'],seed)
    print('SOURCE_DONE', seed, flush=True)
    torch.manual_seed(seed*23)
    stage1=ContinualMentra(copy.deepcopy(base),rank=RANK,readout_rank=READOUT_RANK,reuse=True)
    stage1.add_skill('actor')
    actor=train_current(stage1,'actor',
                       tuple(r['actor'] for r in data['train']),
                       tuple(r['actor'] for r in data['val']),
                       steps=SKILL_STEPS,batch_size=BATCH_SIZE,lr=.015,eval_every=50,
                       seed=seed*19,mastery_threshold=.9)
    print('ACTOR_TRAIN_DONE', seed, actor['optimizer_steps'],flush=True)
    old_before=evaluate_roles(stage1,data['test'])
    print('OLD_EVAL_DONE',flush=True)
    old_digest=parameter_digest(stage1.skills[0].parameters())
    native_digest=stage1.base_hash
    outcomes={}
    for arm in ('reuse','no_reuse','scratch_new_only'):
        print('ARM_BEGIN',arm,flush=True)
        if arm=='scratch_new_only':
            model=ContinualMentra(copy.deepcopy(base),rank=RANK,
                                 readout_rank=READOUT_RANK,reuse=False)
        else:
            model=copy.deepcopy(stage1)
            model.reuse=(arm=='reuse')
        torch.manual_seed(seed*31+11)
        model.add_skill('recipient')
        right_before=parameter_digest(model.skills[-1].parameters())
        result=train_current(model,'recipient',
                             tuple(r['recipient'] for r in data['train']),
                             tuple(r['recipient'] for r in data['val']),
                             steps=SKILL_STEPS,batch_size=BATCH_SIZE,
                             lr=.015,eval_every=50,seed=seed*29,mastery_threshold=.9)
        print('ARM_TRAIN_DONE',arm,flush=True)
        final=evaluate_roles(model,data['test'],old=False)
        print('ARM_EVAL_DONE',arm,flush=True)
        item={'new_task_training':result,
              'new_task_final_test':final,
              'new_task_weights_modified':parameter_digest(model.skills[-1].parameters())!=right_before,
              'new_task_trainable_parameters':sum(p.numel() for p in model.skills[-1].parameters()),
              'model_parameters':sum(p.numel() for p in model.parameters()),
              'source_cost_if_full_portfolio':src['source_steps'],
              'old_actor_model_retained':arm!='scratch_new_only'}
        if arm!='scratch_new_only':
            if model.base_hash!=native_digest or parameter_digest(model.skills[0].parameters())!=old_digest:
                raise AssertionError('OLD_NEURAL_PARAMETERS_CHANGED')
            # Check full prior task outputs, not only neural param hashes.
            after=evaluate_roles(model,data['test'])
            if after!=old_before:raise AssertionError('OLD_OUTPUTS_CHANGED')
            item['old_task_final_test']=after
        outcomes[arm]=item
    return {'seed':seed,'source':src,'split_sizes':{k:len(v) for k,v in data.items()},
            'source_task_training':actor,'source_task_final_test':old_before,
            'outcomes':outcomes,
            'any_arm_new_task_qualified':any(x['new_task_training']['qualified'] for x in outcomes.values())}


def run(seeds):
    if (not seeds or len(set(seeds))!=len(seeds)
            or any(type(s) is not int or s not in DEV_SEEDS for s in seeds)):
        raise ValueError('DEVELOPMENT_SEEDS_ONLY')
    torch.set_num_threads(2)
    return {'status':'DEVELOPMENT_ONLY_NOT_OFFICIAL_MENTRA',
            'experiment':'native-role-binding-readout-transfer',
            'environment':{'python':platform.python_version(),'torch':torch.__version__,
                           'mkldnn':bool(torch.backends.mkldnn.enabled),'threads':torch.get_num_threads()},
            'settings':{'source_steps':SOURCE_STEPS,'skill_steps_each':SKILL_STEPS,
                        'batch_size':BATCH_SIZE,'rank':RANK,'readout_rank':READOUT_RANK,
                        'vocab':256,'native_model':'unchanged native MentraLM'},
            'seeds':list(seeds),'records':[study_seed(s) for s in seeds],
            'limitations':['Original official V0.3 checkpoint weights are unavailable',
                           'Source model trained from scratch on TRAIN-only generated English sentences',
                           'Actor/recipient binding on active and passive syntax is controlled synthetic language',
                           'Training uses labeled actor/recipient answers; task identity supplied',
                           'Seen proper names and verbs; heldout sentences are new combinations, not unknown concepts',
                           'No validation-selected cross-family hidden mechanism, no protected seeds',
                           'No optimizer-state, activation, evaluation, or memory high-watermark CPU cost',
                           'Scratch-new-only arm lacks old skill, not an equal-capability portfolio',
                           'Do not claim decreasing cost from just two tasks or one seed']}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[722,723])
    p.add_argument('--output',required=True)
    args=p.parse_args()
    result=run(args.seeds)
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    for rec in result['records']:
        print(json.dumps({'seed':rec['seed'],
             'actor_test':rec['source_task_final_test']['overall']['exact_match'],
             'arms':{arm:{'test':x['new_task_final_test']['overall']['exact_match'],
                           'val':x['new_task_training']['val_free_generation']['exact_match'],
                           'mastered':x['new_task_training']['qualified'],
                           'steps':x['new_task_training']['optimizer_steps']}
                     for arm,x in rec['outcomes'].items()}},sort_keys=True),flush=True)

if __name__=='__main__':main()
