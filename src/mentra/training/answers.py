"""Answer-span supervision using the existing V2 Session; prompts never receive answer loss.

The shift/masking convention reuses training/exercises.py from the project's
attempt-first implementation. No inference rule or alternative model is used.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path

import torch

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import atomic_json, save
from ..data.packing import Packed
from .session import Session


def supervised(prompt, answer, tokenizer, context):
    prefix=[1,*tokenizer.encode(prompt)]
    target=[*tokenizer.encode(answer),2]
    sequence=prefix+target
    if not answer or len(sequence)-1>context:raise ValueError('empty answer or supervised example exceeds context')
    return torch.tensor(sequence[:-1]),torch.tensor([0]*(len(prefix)-1)+target)


def padded(rows, size):
    result=[]
    for start in range(0,len(rows),size):
        group=rows[start:start+size];width=max(len(x) for x,_ in group)
        result.append(tuple(torch.stack([torch.nn.functional.pad(row[k],(0,width-len(row[k])))
                                        for row in group]) for k in (0,1)))
    return result


def quotas(total, count, fraction=.15):
    """Cumulative integer rehearsal quota; rounding cannot drift across updates."""
    from decimal import Decimal
    return int(Decimal(total+count)*Decimal(str(fraction)))-int(Decimal(total)*Decimal(str(fraction)))


def train_answers(origin, tokenizer, examples, rehearsal, output, options, parent, *,
                  unrelated=False, labels_per_update=64, checkpoint_every=100):
    if not examples or any(r.get('partition')!='train' for r in examples):
        raise ValueError('answer supervision requires TRAIN examples only')
    if not rehearsal or any(r.get('split')!='train' for r in rehearsal):
        raise ValueError('rehearsal requires prior TRAIN documents only')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    session=Session(options,tokenizer,origin=origin)
    prepared=[supervised(r['prompt'],r['answer'],tokenizer,options.sequence_length) for r in examples]
    old=Packed(rehearsal,tokenizer,min(16,options.sequence_length))
    history=[];total=replayed=0;started=time.monotonic();latest=None
    exposure={r['id']:0 for r in examples};partial=False
    for step in range(1,options.total_steps+1):
        if options.max_runtime_seconds is not None and time.monotonic()-started>=options.max_runtime_seconds:
            partial=True;break
        r=quotas(total,labels_per_update);new=labels_per_update-r
        if unrelated:
            groups=[];left=new
            while left:
                n=min(left,old.length);groups.append(old.sample(1,session.rng,n));left-=n
        else:
            rows=[];left=new
            while left:
                index=int(torch.randint(len(prepared),(),generator=session.rng))
                x,y=prepared[index];y=y.clone();positions=(y!=0).nonzero().flatten()
                n=min(left,len(positions));y[positions[n:]]=0;rows.append((x,y))
                exposure[examples[index]['id']]+=1;left-=n
            groups=padded(rows,options.batch_size)
        left=r
        while left:
            n=min(left,old.length);groups.append(old.sample(1,session.rng,n));left-=n
        metric=session.update(groups);total+=labels_per_update;replayed+=r
        if metric['labels']!=labels_per_update:raise RuntimeError('supervised label budget mismatch')
        history.append({'step':step,'new_labels':new,'replay_labels':r,**metric})
        if step%25==0:print(f"{'control' if unrelated else 'candidate'} step={step} loss={metric['loss']:.6f} labels={total} replay={replayed}",flush=True)
        if step%checkpoint_every==0 or step==options.total_steps:
            latest=_save(session,output,history,examples,rehearsal,parent,step,exposure,unrelated,total,replayed)
    if not history:raise RuntimeError('runtime expired before any neural update')
    if latest is None or history[-1]['step']%checkpoint_every and partial:
        latest=_save(session,output,history,examples,rehearsal,parent,history[-1]['step'],exposure,unrelated,total,replayed)
    session.runtime.synchronize()
    return session,{'checkpoint':str(latest),'sha256':file_sha256(latest),'weights_sha256':history and session.snapshot(
        step=history[-1]['step'],history=history,sources={},parent=parent)['weights_sha256'],
        'initial_weights_sha256':session.initial_hash,'labels':total,'replay_labels':replayed,
        'replay_fraction':replayed/total,'updates':len(history),'complete':len(history)==options.total_steps,
        'seconds':time.monotonic()-started,'input_tokens':sum(m['input_tokens'] for m in history),
        'execution':session.runtime.identity(),'hardware':session.runtime.memory(),'history':history,'exposures':exposure}


def _save(session,output,history,examples,rehearsal,parent,step,exposure,unrelated,total,replayed):
    state=session.snapshot(step=step,history=history,parent=parent,
        sources={'teaching':[r['sha256'] for r in examples],'rehearsal':[(r['id'],r['sha256']) for r in rehearsal]},
        extra={'run_schema':'mentra-answer-run-v1','objective':'answer_only_with_eos; prompt_labels_masked',
               'replay_fraction':.15,'label_budget':total,'replay_labels':replayed,'unrelated_control':unrelated,
               'example_exposures':dict(exposure)})
    path=save(state,output/'snapshots'/uuid.uuid4().hex)
    atomic_json({'checkpoint':str(path.relative_to(output)),'sha256':file_sha256(path)},output/'progress.json')
    return path
