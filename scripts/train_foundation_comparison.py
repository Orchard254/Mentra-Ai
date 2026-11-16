"""Train one authorized V2 same/different lesson from verified accepted weights.

Only TRAIN examples update weights. Private heldout responses are scored once
before teaching and once after each fixed-budget arm; they never select feedback.
The accepted input checkpoint and frozen tokenizer are immutable.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import string
from dataclasses import asdict
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import atomic_json, load, restore_model, tokenizer_from_state
from mentra.artifacts.runs import atomic_text
from mentra.data.documents import load_documents, windows
from mentra.evaluation.language import next_token_metrics
from mentra.inference.language import sample
from mentra.tokenization.bpe import digest
from mentra.training.answers import supervised, train_answers
from mentra.training.language import LanguageOptions

ROOT=Path(__file__).resolve().parents[1]
PROMPT=re.compile(r'^SAME\? (\S+) \| (\S+)$')


def row(identity,question,answer,partition,source):
    match=PROMPT.fullmatch(question)
    if not match:raise ValueError('unsupported comparison prompt')
    a,b=match.groups()
    if answer!=('SAME' if a==b else 'DIFFERENT'):raise ValueError('incorrect teacher answer')
    domain='numbers' if a.isascii() and b.isascii() and a.isdigit() and b.isdigit() else 'letters'
    r={'id':identity,'question':question,'prompt':'Question: '+question+'\nAnswer:',
       'answer':answer,'partition':partition,'domain':domain,'operands':[a,b],'source':source}
    return {**r,'sha256':digest(r)}


def prepare(materials):
    train=[]
    for name in ('foundation_lessons.jsonl','foundation_guided_train.jsonl','foundation_independent_train.jsonl',
                 'foundation_literacy_contrastive_train_v1.jsonl'):
        for line in (materials/name).read_text(encoding='utf-8').splitlines():
            r=json.loads(line)
            if r.get('lesson_id',r.get('id'))!='F3-01':continue
            examples=r['worked_examples'] if name=='foundation_lessons.jsonl' else [r]
            for e in examples:
                train.append(row(e['id'],e['prompt'],e.get('answer',e.get('teacher_answer')),'train',name))
    if len({r['question'] for r in train})!=len(train):raise ValueError('duplicate authored TRAIN questions')
    seen={r['question'].casefold() for r in train};rng=random.Random(1729)
    numbers=[str(n) for n in [*range(80),*range(200,300),303,330] if n not in {5,6,8,9}]
    def add(domain,answer):
        for _ in range(10000):
            if domain=='numbers':a=rng.choice(numbers);b=a if answer=='SAME' else rng.choice(numbers)
            else:
                n=rng.randint(1,4);a=''.join(rng.choice('ABCDEFGHabcdefgh') for _ in range(n))
                b=a if answer=='SAME' else ''.join(rng.choice('ABCDEFGHabcdefgh') for _ in range(n))
            question=f'SAME? {a} | {b}'
            if (a==b)!=(answer=='SAME') or question.casefold() in seen:continue
            r=row(f'generated-train-{len(train):04d}',question,answer,'train','original deterministic expansion')
            train.append(r);seen.add(question.casefold());return
        raise ValueError('could not construct unique TRAIN material')
    for domain in ('letters','numbers'):
        for answer in ('SAME','DIFFERENT'):
            while sum(r['domain']==domain and r['answer']==answer for r in train)<64:add(domain,answer)
    used={s.casefold() for r in train for s in r['operands']}
    held=[];rng=random.Random(909);held_seen=set()
    def held_group(domain,length,pool,count):
        for answer in ('SAME','DIFFERENT'):
            for _ in range(count//2):
                for _ in range(10000):
                    def operand():
                        return rng.choice(pool) if domain=='numbers' else ''.join(rng.choice(pool) for _ in range(length))
                    a=operand();b=a if answer=='SAME' else operand();q=f'SAME? {a} | {b}'
                    family=tuple(sorted((a.casefold(),b.casefold())))
                    if a.casefold() in used or b.casefold() in used or family in held_seen or (a==b)!=(answer=='SAME'):continue
                    held_seen.add(family);held.append(row(f'unseen-{len(held):03d}',q,answer,'heldout','independent operand families'));break
                else:raise ValueError('insufficient unseen operand families')
    for n in range(1,5):held_group('letters',n,string.ascii_uppercase[8:]+string.ascii_lowercase[8:],16)
    held_group('numbers',1,['5','6','8','9'],8)
    held_group('numbers',2,[str(n) for n in range(80,100)],28)
    held_group('numbers',3,[str(n) for n in range(100,200)],28)
    dev_prompts={json.loads(line)['prompt'].casefold() for line in (materials/'foundation_public_development_no_answers.jsonl').read_text().splitlines()}
    if seen & dev_prompts or seen & {r['question'].casefold() for r in held}:raise ValueError('TRAIN/heldout leakage')
    return train,held


def assess(model,tokenizer,examples):
    items=[]
    for r in examples:
        response=sample(model,tokenizer,r['prompt'],max_new_tokens=16,seed=42,greedy=True)
        text=response['continuation'].strip();correct=text==r['answer'];formatted=text in {'SAME','DIFFERENT'}
        items.append({'id':r['id'],'domain':r['domain'],'expected':r['answer'],'response':response,
                      'correct':correct,'format_compliant':formatted,'error':None if correct else
                      'empty' if not text else 'wrong_comparison' if formatted else 'response_format'})
    by_group={}
    for domain in ('letters','numbers'):
        for answer in ('SAME','DIFFERENT'):
            group=[i for i in items if i['domain']==domain and i['expected']==answer]
            by_group[domain+'/'+answer]={'correct':sum(i['correct'] for i in group),'total':len(group)}
    return {'correct':sum(i['correct'] for i in items),'total':len(items),
            'accuracy':sum(i['correct'] for i in items)/len(items),
            'format_compliance':sum(i['format_compliant'] for i in items)/len(items),'by_group':by_group,'raw':items}


def retention(model,records,tokenizer):
    return {stage:next_token_metrics(model,windows([r for r in records if r['stage']==stage],tokenizer,128,split='development'))
            for stage in sorted({r['stage'] for r in records})}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--parent-sha256',required=True)
    p.add_argument('--parent-record',type=Path,required=True);p.add_argument('--prior-corpus',type=Path,required=True)
    p.add_argument('--materials',type=Path,default=ROOT/'data/curricula/academy_materials_v1')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=400)
    p.add_argument('--max-seconds',type=float,default=600);p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args();torch.set_num_threads(1)
    if args.steps<1:p.error('positive step count required')
    state=load(args.checkpoint,expected_sha256=args.parent_sha256);tok=tokenizer_from_state(state)
    record=json.loads(args.parent_record.read_text())
    if record.get('digest')!=digest({k:v for k,v in record.items() if k!='digest'}) or record.get('status')!='accepted_development':
        raise ValueError('unverified accepted-parent record')
    if record['checkpoint_sha256']!=args.parent_sha256 or record['weights_sha256']!=state['weights_sha256']:
        raise ValueError('checkpoint is not the recorded accepted parent')
    prior=load_documents(args.prior_corpus);by_id={r['id']:r for r in prior}
    for identity,sha,split in state['sources']['receipts']:
        if identity not in by_id or by_id[identity]['sha256']!=sha or by_id[identity]['split']!=split:
            raise ValueError('missing or altered prior accepted source')
    old=[by_id[i] for i,_,s in state['sources']['receipts'] if s=='train']
    dev=[by_id[i] for i,_,s in state['sources']['receipts'] if s=='development']
    old=list({r['id']:r for r in old}.values());dev=list({r['id']:r for r in dev}.values())
    scope=json.loads((args.materials/'scope.json').read_text())
    if scope.get('foundation_entry_lesson')!='F3-01':raise ValueError('selected lesson differs from active entry curriculum')
    train,held=prepare(args.materials)
    for r in train:supervised(r['prompt'],r['answer'],tok,128)
    sources={r['sha256'] for r in old}|{sha for _,sha in tok.sources}
    for r in train+held:
        if hashlib.sha256(r['question'].encode()).hexdigest() in sources:raise ValueError('teaching/evaluation source collision')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    parent={'path':str(args.checkpoint.resolve()),'sha256':args.parent_sha256}
    options=LanguageOptions(experiment=True,model=state['config'],sequence_length=128,total_steps=args.steps,
        batch_size=4,learning_rate=.0003,seed=42,device='cpu',max_runtime_seconds=args.max_seconds,
        lesson_id='V2/Academy/same-different-numeric-001')
    protocol={'schema':'mentra-comparison-training-v1','parent':parent,'parent_weights_sha256':state['weights_sha256'],
        'tokenizer_sha256':tok.sha256,'model':state['config'],'options':asdict(options),'train_sha256':digest(train),
        'heldout_sha256':digest(held),'train_count':len(train),'heldout_count':len(held),'replay_fraction':.15,
        'objective':'answer tokens plus EOS; prompt tokens masked; no tokenizer fitting or model reset',
        'controls':['unchanged accepted parent','unrelated prior-TRAIN text with matched supervised-label budget'],
        'acceptance':{'min_accuracy':.8,'min_improvement':.25,'min_control_margin':.15,
                      'min_group_accuracy':.75,'min_format_compliance':.95,'max_retention_loss_increase':.25},
        'source_sha256':{str(p.relative_to(ROOT)):file_sha256(p) for p in [Path(__file__).resolve(),ROOT/'src/mentra/training/answers.py',ROOT/'src/mentra/training/session.py']},
        'generation_seeds':{'train':1729,'heldout':909},
        'scoring':'exact label after stripping boundary whitespace; unedited response preserved',
        'authorization':'owner instruction: okay train; selected V2 same/different lesson only',
        'limitations':['single seed, public task formulation, disjoint operand transfer not sealed external examination',
                       'previous acceptance supplied heldout LM loss, not certified prior behavioral skills',
                       'equal supervised labels do not imply equal FLOPs or wall time']}
    atomic_json(protocol,out/'protocol.json')
    for name,rows in [('train',train),('heldout',held)]:atomic_text(''.join(json.dumps(r)+'\n' for r in rows),out/(name+'.jsonl'))
    if args.prepare_only:print(json.dumps(protocol,indent=2));return
    model=restore_model(state);before=assess(model,tok,held);ret_before=retention(model,dev,tok)
    practice_before=assess(model,tok,train)
    atomic_json({'heldout':before,'train':practice_before,'retention':ret_before},out/'before.json')
    del model;gc.collect()
    reports={}
    for name in ('control','candidate'):
        session,training=train_answers(state,tok,train,old,out/name,options,parent,unrelated=name=='control')
        report={'training':training,'heldout':assess(session.model,tok,held),
                'train':assess(session.model,tok,train),'retention':retention(session.model,dev,tok)}
        delta=sum(float((v.detach().cpu()-state['model'][n]).double().square().sum()) for n,v in session.model.named_parameters())**.5
        report['parameter_delta_l2']=delta
        report['weights_changed']=training['weights_sha256']!=state['weights_sha256'] and delta>0
        atomic_json(report,out/(name+'.json'));reports[name]=report
        del session;gc.collect()
    candidate,control=reports['candidate'],reports['control'];after=candidate['heldout'];c=protocol['acceptance'];reasons=[]
    if not all(r['training']['complete'] and r['weights_changed'] for r in reports.values()):reasons.append('incomplete or no neural weight change')
    if after['accuracy']<c['min_accuracy']:reasons.append('unseen accuracy below 80%')
    if after['accuracy']-before['accuracy']<c['min_improvement']:reasons.append('improvement below 25 percentage points')
    if after['accuracy']-control['heldout']['accuracy']<c['min_control_margin']:reasons.append('advantage over unrelated control below 15 percentage points')
    if after['format_compliance']<c['min_format_compliance']:reasons.append('response-format compliance below 95%')
    for name,g in after['by_group'].items():
        if g['correct']/g['total']<c['min_group_accuracy']:reasons.append('failed transfer group: '+name)
    for stage,b in ret_before.items():
        if candidate['retention'][stage]['loss']-b['loss']>c['max_retention_loss_increase']:reasons.append('retention regression: '+stage)
    if file_sha256(args.checkpoint)!=args.parent_sha256 or tokenizer_from_state(load(args.checkpoint)).sha256!=tok.sha256:
        raise ValueError('accepted input changed during training')
    decision={'status':'rejected' if reasons else 'accepted_scoped_candidate','reasons':reasons,
              'safe_checkpoint':parent if reasons else {'path':candidate['training']['checkpoint'],'sha256':candidate['training']['sha256']},
              'canonical_accepted_weights_overwritten':False,'advance_to_next_lesson':not reasons}
    result={'protocol':protocol,'before':before,'practice_before':practice_before,'retention_before':ret_before,
            **reports,'decision':decision}
    atomic_json(result,out/'report.json')
    lines=['# Same/different training results','',f"Decision: {decision['status']}",'',
           '| Measure | Parent | Candidate | Unrelated control |','|---|---:|---:|---:|',
           f"| Unseen exact accuracy | {before['accuracy']:.4f} | {after['accuracy']:.4f} | {control['heldout']['accuracy']:.4f} |",
           f"| TRAIN exact accuracy | {practice_before['accuracy']:.4f} | {candidate['train']['accuracy']:.4f} | {control['train']['accuracy']:.4f} |",'']
    for name,g in after['by_group'].items():lines.append(f"{name}: {g['correct']}/{g['total']}")
    lines+=['','Retention (held-out LM loss; no prior task mastery implied):']
    for stage,b in ret_before.items():lines.append(f"{stage}: {b['loss']:.6f} -> {candidate['retention'][stage]['loss']:.6f}")
    lines+=['','Rejection reasons: '+json.dumps(reasons),'','Unedited sample outputs:']
    for item in after['raw'][:8]:lines.append(json.dumps(item,ensure_ascii=True))
    atomic_text('\n'.join(lines)+'\n',out/'report.md')
    print(json.dumps({'out':str(out),'parent_accuracy':before['accuracy'],'candidate_accuracy':after['accuracy'],
                      'control_accuracy':control['heldout']['accuracy'],'decision':decision},indent=2))


if __name__=='__main__':main()
