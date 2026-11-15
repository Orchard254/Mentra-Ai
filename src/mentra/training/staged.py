"""Ordered V2 stages with exact replay-label budgets and crash-safe native recovery."""
from __future__ import annotations

import math
import time
from decimal import Decimal
from pathlib import Path

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import atomic_json, load, tokenizer_from_state
from ..artifacts.runs import SCHEMA, engine_hash, publish, recover, run_lock, snapshot
from ..curriculum.academy import Curriculum
from ..data.packing import Packed
from ..data.stages import StageDataset
from ..evaluation.language import next_token_metrics
from ..evaluation.staged import load_probes, observe, probes_hash, write_reports
from ..tokenization.bpe import ByteBPE
from .language import learning_rate
from .session import Session


def replay_quota(labels, fraction):
    return int(Decimal(labels)*Decimal(str(fraction)))


def budget(stage, packed, options):
    per_step=options.batch_size*options.gradient_accumulation*options.sequence_length
    labels=stage.steps*per_step if stage.steps else math.ceil(stage.epochs*packed.token_count)
    return labels,math.ceil(labels/per_step)


def batches(current, replay, options, rng, start, count, fraction):
    """Replay is a cumulative fraction of supervised token labels, including partial epochs."""
    result=[];used=old=0
    capacity=options.batch_size*options.sequence_length
    while used<count:
        n=min(capacity,count-used)
        r=replay_quota(start+used+n,fraction)-replay_quota(start+used,fraction)
        if n-r:result.append(current.sample(options.batch_size,rng,n-r))
        if r:result.append(replay.sample(options.batch_size,rng,r))
        used+=n;old+=r
    return result,old


def gate_reasons(stage, before, after):
    gate=stage.gate;current=after[stage.name]
    reasons=[]
    if not all(math.isfinite(v['loss']) for v in after.values()):reasons.append('nonfinite held-out loss')
    if 'max_heldout_loss' in gate and current['loss']>gate['max_heldout_loss']:
        reasons.append(f"held-out loss {current['loss']:.6f} > {gate['max_heldout_loss']}")
    if 'target_perplexity' in gate and current['perplexity']>gate['target_perplexity']:
        reasons.append(f"perplexity {current['perplexity']:.6f} > {gate['target_perplexity']}")
    limits=gate.get('max_retention_regression',{})
    for name in before:
        if name==stage.name:continue
        limit=limits.get(name) if isinstance(limits,dict) else limits
        if limit is not None and after[name]['loss']-before[name]['loss']>limit:
            reasons.append(f"retention {name}: loss increase {after[name]['loss']-before[name]['loss']:.6f} > {limit}")
    return reasons


def evaluate(session, data, tokenizer, names):
    return {n:next_token_metrics(session.model,Packed(data.stages[n].heldout,tokenizer,
                       session.options.sequence_length).evaluation()) for n in names}


def run_curriculum(curriculum, out, *, resume=False, from_checkpoint=None, stop_after_stage=None,
                   stop_after_steps=None, seed=None, device=None, tokenizer_path=None, mode='staged'):
    c=Curriculum.load(curriculum);out=Path(out).resolve()
    names=[s.name for s in c.stages]
    if stop_after_stage is not None and stop_after_stage not in names:raise ValueError('unknown stop-after-stage')
    if stop_after_steps is not None and stop_after_steps<1:raise ValueError('stop-after-steps must be positive')
    if mode not in {'staged','shuffled','scratch-per-stage'}:raise ValueError('unknown training mode')
    if mode=='scratch-per-stage' and from_checkpoint:raise ValueError('scratch-per-stage starts fresh; from-checkpoint would change this baseline')
    if resume and from_checkpoint:raise ValueError('resume and from-checkpoint are mutually exclusive')
    data=StageDataset.load(c);data.validate()
    with run_lock(out):
        return _run(c,data,out,resume,from_checkpoint,stop_after_stage,stop_after_steps,seed,device,tokenizer_path,mode)


def _run(c,data,out,resume,from_checkpoint,stop_stage,stop_steps,seed,device,tokenizer_path,mode):
    names=[s.name for s in c.stages];origin=load(from_checkpoint) if from_checkpoint else None
    probes=load_probes(c)
    tokenfile=out/'tokenizer.json'
    tokenizer=(tokenizer_from_state(origin) if origin else ByteBPE.load(tokenizer_path) if tokenizer_path else
               ByteBPE.load(tokenfile) if tokenfile.exists() else data.fit_tokenizer(
                   c.raw.get('tokenizer',{}).get('vocab_size',c.options(c.stages[0],1).configuration().vocab_size),
                   experiment=c.raw.get('experiment',False)))
    data.validate_tokenizer(tokenizer);tokenizer.save(tokenfile)
    options=c.options(c.stages[0],1,seed=seed,device=device)
    identity={'curriculum_sha256':c.sha256,'data_sha256':data.sha256,'tokenizer_sha256':tokenizer.sha256,
              'seed':options.seed,'mode':mode,'engine_sha256':engine_hash(),'probes_sha256':probes_hash(probes)}
    parent=None
    if resume:
        origin,_pointer=recover(out);p=origin['run']
        if p['identity']!=identity:raise ValueError('resume configuration, data, tokenizer, seed, mode or implementation changed')
        options=c.options(c.stages[min(p['index'],len(c.stages)-1)],p['stage_steps'],seed=seed,device=device)
        session=Session(options,tokenizer,origin=origin,exact=True);parent=origin['parent']
        cursor_target=out/_pointer['checkpoint']
        if p['last_good'] is None and p['stage'] is None:
            p['last_good']=publish(cursor_target,out,'initial.pt')
        if p['status']=='passed':
            p['last_good']=publish(cursor_target,out,f"stage-{p['stage']}.pt")
            p['index']+=1;p['status']='ready'
            snapshot(session,out,p,step=p['stage_step'],parent=parent)
        if p['status']=='failed':publish(cursor_target,out,f"rejected-{p['stage']}.pt")
        if p['status'] in {'failed','complete'}:
            write_reports(out,p,session);return p
    else:
        if (out/'progress.json').exists():raise ValueError('run already exists; use --resume or a different --out')
        index=0
        if origin:
            parent={'path':str(Path(from_checkpoint).resolve()),'sha256':file_sha256(from_checkpoint)}
            if origin.get('run_schema')==SCHEMA:
                old=origin['run']
                if old.get('status')!='passed':raise ValueError('from-checkpoint requires a passed stage checkpoint')
                index=names.index(old['stage'])+1
                if index>=len(names):raise ValueError('checkpoint already completed the last stage')
        session=Session(options,tokenizer,origin=origin,carry=bool(origin))
        p={'identity':identity,'sources':data.receipts(),'curriculum':c.raw,'index':index,'stage':None,
           'stage_step':0,'stage_steps':1,'stage_labels':0,'status':'ready','curves':[],'results':[],
           'last_good':parent,'initial_weights_sha256':session.initial_hash,'initial_tokens':session.tokens,
           'initial_global_step':session.global_step,'elapsed_seconds':0.,'stage_parent':parent,
           'initial_observations':observe(session,c,probes,names[:index+1])}
        target,_pointer=snapshot(session,out,p,step=0,parent=parent)
        if parent is None:p['last_good']=publish(target,out,'initial.pt')
    atomic_json({'frozen':True,'tokenizer_sha256':tokenizer.sha256,'actual_vocab_size':tokenizer.vocab_size,
                 'data_sha256':data.sha256},out/'tokenizer-manifest.json')
    atomic_json(c.raw,out/'curriculum.json')
    all_train=Packed([d for stage_data in data.stages.values() for d in stage_data.train],tokenizer,options.sequence_length)
    if stop_stage is not None and p['index']>names.index(stop_stage):
        write_reports(out,p,session)
        print(f'STOP requested stage {stop_stage} is already complete; no further updates')
        return p
    started=invocation_started=time.monotonic();updates=0
    while p['index']<len(c.stages):
        i=p['index'];stage=c.stages[i];current=Packed(data.stages[stage.name].train,tokenizer,options.sequence_length)
        labels,steps=budget(stage,current,options)
        options=c.options(stage,steps,seed=seed,device=device);session.options=options
        if p['status']!='training':
            before=evaluate(session,data,tokenizer,names[:i+1])
            if mode=='scratch-per-stage':
                old_steps,old_tokens=session.global_step,session.tokens
                session=Session(options,tokenizer)
                session.global_step,session.tokens=old_steps,old_tokens
            p.update(stage=stage.name,stage_step=0,stage_steps=steps,stage_labels=0,status='training',
                     stage_parent=p['last_good'],before=before,
                     stage_replay_labels=0)
            if stage.optimizer_reset:session.reset_optimizer(options.learning_rate*stage.learning_rate_scale)
            parent=None if mode=='scratch-per-stage' else p['stage_parent']
            target,_pointer=snapshot(session,out,p,step=0,parent=parent)
        replay=Packed([d for n in stage.replay_from for d in data.stages[n].train],tokenizer,options.sequence_length) if stage.replay_from else None
        capacity=options.batch_size*options.gradient_accumulation*options.sequence_length
        while p['stage_step']<steps:
            count=min(capacity,labels-p['stage_labels'])
            examples,old=batches(all_train if mode=='shuffled' else current,replay,options,session.rng,
                                 p['stage_labels'],count,0. if mode=='shuffled' else stage.replay_fraction)
            rate=learning_rate(p['stage_step']+1,options)*stage.learning_rate_scale
            for group in session.optimizer.param_groups:group['lr']=rate
            stats=session.update(examples);updates+=1
            p['stage_step']+=1;p['stage_labels']+=count;p['stage_replay_labels']+=old
            p['curves'].append({'stage':stage.name,'step':p['stage_step'],'global_step':session.global_step,
                                'learning_rate':rate,'replay_labels':old,**stats})
            now=time.monotonic();elapsed=now-started
            runtime_expired=(options.max_runtime_seconds is not None and now-invocation_started>=options.max_runtime_seconds)
            pause=(stop_steps is not None and updates>=stop_steps) or runtime_expired
            if p['stage_step']%options.eval_every==0 or p['stage_step']==steps or pause:
                p['elapsed_seconds']+=elapsed;started=time.monotonic()
                target,_pointer=snapshot(session,out,p,step=p['stage_step'],parent=parent)
                write_reports(out,p,session)
            if pause and p['stage_step']<steps:
                print(f"PAUSED {stage.name} step {p['stage_step']}/{steps}; resume with --resume")
                return p
        after=evaluate(session,data,tokenizer,names[:i+1]);reasons=gate_reasons(stage,p['before'],after)
        result={'stage':stage.name,'before':p['before'],'after':after,'reasons':reasons,'passed':not reasons,
                'labels':p['stage_labels'],'replay_labels':p['stage_replay_labels'],
                'observations':observe(session,c,probes,names[:i+1])}
        p['results'].append(result);p['status']='failed' if reasons else 'passed'
        p['elapsed_seconds']+=time.monotonic()-started;started=time.monotonic()
        target,_pointer=snapshot(session,out,p,step=p['stage_step'],parent=parent)
        if reasons:
            publish(target,out,f'rejected-{stage.name}.pt')
            write_reports(out,p,session)
            print(f"STOP {stage.name}: {'; '.join(reasons)}; last good: {p['last_good']['path']}")
            return p
        p['last_good']=publish(target,out,f'stage-{stage.name}.pt')
        print(f"PASS {stage.name}: held-out loss={after[stage.name]['loss']:.6f}; labels={p['stage_labels']}; replay={p['stage_replay_labels']}")
        p['index']+=1;p['status']='ready'
        target,_pointer=snapshot(session,out,p,step=p['stage_step'],parent=parent)
        write_reports(out,p,session)
        if stop_stage==stage.name or (stop_steps is not None and updates>=stop_steps):return p
        if (p['index']<len(c.stages) and options.max_runtime_seconds is not None and
            time.monotonic()-invocation_started>=options.max_runtime_seconds):
            print(f"PAUSED after {stage.name}: configured runtime limit reached; resume with --resume")
            return p
    p['status']='complete';p['final_heldout']=evaluate(session,data,tokenizer,names)
    snapshot(session,out,p,step=p['stage_step'],parent=parent)
    write_reports(out,p,session)
    print(f"COMPLETE {out}; accepted checkpoints remain immutable")
    return p
