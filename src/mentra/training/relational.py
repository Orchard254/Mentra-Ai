"""Controlled relational objectives on native Transformer logits, with fixed paired exposures."""
from __future__ import annotations

import hashlib
import math
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import atomic_json, save, weights_digest
from ..artifacts.runs import recover
from ..data.packing import Packed
from ..tokenization.bpe import digest
from .answers import padded, supervised
from .session import Session

MODES=('uniform','decision','paired','unrelated')


def comparison_objective(logits,targets,label_ids,mode):
    """Full-vocabulary decision CE; the pair term compares predictions, never solves inputs."""
    if mode not in MODES[:3]:raise ValueError('invalid relational objective')
    if targets.shape[0]!=4 or any(not bool(row.any()) for row in targets):raise ValueError('four supervised quartet rows required')
    first=(targets!=0).long().argmax(1);rows=torch.arange(4,device=targets.device)
    expected=torch.tensor([label_ids[0],label_ids[1],label_ids[0],label_ids[1]],device=targets.device)
    if not torch.equal(targets[rows,first],expected):raise ValueError('quartet labels must be SAME, DIFFERENT, SAME, DIFFERENT')
    positions=logits[rows,first]
    decision=F.cross_entropy(positions,expected)
    rest=targets.clone();rest[rows,first]=0
    continuation=F.cross_entropy(logits.flatten(0,1),rest.flatten(),ignore_index=0)
    ordinary=F.cross_entropy(logits.flatten(0,1),targets.flatten(),ignore_index=0)
    odds=positions[:,label_ids[0]]-positions[:,label_ids[1]]
    contrasts=torch.stack([odds[0]-odds[1],odds[0]-odds[3],odds[2]-odds[1],odds[2]-odds[3]])
    pair=F.softplus(1.-contrasts).mean()
    base=.8*decision+.2*continuation
    loss=ordinary if mode=='uniform' else base if mode=='decision' else (base+.2*pair)/1.2
    return loss,{'decision_ce':float(decision.detach()),'continuation_ce':float(continuation.detach()),
                 'ordinary_ce':float(ordinary.detach()),'pair_penalty':float(pair.detach())}


def train_relational(origin,tokenizer,groups,rehearsal,out,options,parent,mode,*,prepared_groups=None,stop_after=None):
    if mode not in MODES or origin is None:raise ValueError('accepted parent and declared objective required')
    if any(r['partition']!='train' for g in groups for r in g['items']):raise ValueError('only TRAIN quartets may update weights')
    if not rehearsal or any(r['split']!='train' for r in rehearsal):raise ValueError('rehearsal must use verified prior TRAIN')
    if options.total_steps%17:raise ValueError('updates must be a multiple of 17 for exact 15% token rehearsal')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    expected_sources={'groups_sha256':digest(groups),'rehearsal':[(r['id'],r['sha256']) for r in rehearsal]}
    recovery=None
    if (out/'progress.json').exists():
        recovery,pointer=recover(out)
        if (recovery['sources']!=expected_sources or digest(recovery['protocol'])!=digest(asdict(options)) or
            recovery.get('objective')!=mode or recovery.get('relational_engine_sha256')!=engine_hash() or recovery['parent']!=parent):
            raise ValueError('relational exact recovery source/objective/engine mismatch')
    session=Session(options,tokenizer,origin=recovery or origin,exact=recovery is not None)
    prepared=prepared_groups if prepared_groups is not None else [[supervised(r['prompt'],r['answer'],tokenizer,options.sequence_length) for r in g['items']] for g in groups]
    if any(sum(int((y!=0).sum()) for _,y in g)!=30 for g in prepared):raise ValueError('frozen answer-token budget changed')
    labels=(tokenizer.encode('SAME')[0],tokenizer.encode('DIFFERENT')[0])
    old=Packed(rehearsal,tokenizer,16)
    history=list(recovery['loss_history']) if recovery else [];schedule=[r['groups'] for r in history]
    new_total=recovery['new_labels'] if recovery else 0;replay_total=recovery['replay_labels'] if recovery else 0
    elapsed_base=recovery.get('elapsed_training_seconds',0.) if recovery else 0.
    started=time.monotonic();checkpoint=out/pointer['checkpoint'] if recovery else None
    for step in range(len(history)+1,options.total_steps+1):
        if (stop_after is not None and step>stop_after) or (options.max_runtime_seconds is not None and time.monotonic()-started>=options.max_runtime_seconds):break
        indices=torch.randint(len(groups),(2,),generator=session.rng).tolist()
        schedule.append([groups[i]['id'] for i in indices])
        # 60 new labels/update; ceil(3/17 * cumulative new labels) is 15% of total.
        new_total+=60;needed=(new_total*3+16)//17-replay_total
        if mode=='unrelated':
            batches=[];remaining=60
            while remaining:
                n=min(remaining,16);batches.append(old.sample(1,session.rng,n));remaining-=n
        else:batches=[padded(prepared[i],4)[0] for i in indices]
        batches.append(old.sample(1,session.rng,needed));metrics=[]
        def objective(logits,targets,index,_metrics=metrics):
            if mode=='unrelated' or index>=2:return F.cross_entropy(logits.flatten(0,1),targets.flatten(),ignore_index=0)
            loss,parts=comparison_objective(logits,targets,labels,mode);_metrics.append(parts);return loss
        update=session.update(batches,objective=objective);replay_total+=needed
        if update['labels']!=60+needed:raise RuntimeError('relational/rehearsal label accounting mismatch')
        history.append({'step':step,'groups':schedule[-1],'new_labels':60,'replay_labels':needed,'objective':mode,**update,
                        'components':{k:sum(m[k] for m in metrics)/len(metrics) for k in metrics[0]} if metrics else {}})
        if step%20==0:print(f'{mode}: {step}/{options.total_steps}; optimized_loss={update["loss"]:.6f}',flush=True)
        if step%170==0 or step==options.total_steps:
            checkpoint=_save(session,out,history,parent,groups,rehearsal,mode,new_total,replay_total,schedule,elapsed_base+time.monotonic()-started)
    if not history:raise RuntimeError('no update before runtime limit')
    if checkpoint is None or len(history)%170 and len(history)!=options.total_steps:
        checkpoint=_save(session,out,history,parent,groups,rehearsal,mode,new_total,replay_total,schedule,elapsed_base+time.monotonic()-started)
    delta=math.sqrt(sum(float((v.detach().cpu()-origin['model'][n]).double().square().sum()) for n,v in session.model.named_parameters()))
    return session,{'checkpoint':str(checkpoint),'checkpoint_sha256':file_sha256(checkpoint),
        'weights_sha256':weights_digest(session.model),'initial_weights_sha256':session.initial_hash,
        'parameter_delta_l2':delta,'updates':len(history),'complete':len(history)==options.total_steps,
        'labels':new_total+replay_total,'new_labels':new_total,'replay_labels':replay_total,
        'replay_fraction':replay_total/(new_total+replay_total),'input_tokens':sum(h['input_tokens'] for h in history),
        'seconds':elapsed_base+time.monotonic()-started,'schedule_sha256':digest(schedule),'history':history,
        'execution':session.runtime.identity(),'hardware':session.runtime.memory()}


def _save(session,out,history,parent,groups,rehearsal,mode,new,replay,schedule,elapsed):
    state=session.snapshot(step=len(history),history=history,parent=parent,
        sources={'groups_sha256':digest(groups),'rehearsal':[(r['id'],r['sha256']) for r in rehearsal]},
        extra={'run_schema':'mentra-relational-objectives-v1','elapsed_training_seconds':elapsed,'objective':mode,'decision_fraction':.8,
               'pair_weight':.2 if mode=='paired' else 0.,'pair_margin':1.,'new_labels':new,'relational_engine_sha256':engine_hash(),
               'replay_labels':replay,'exposure_schedule_sha256':digest(schedule)})
    path=save(state,out/'snapshots'/uuid.uuid4().hex)
    atomic_json({'checkpoint':str(path.relative_to(out)),'sha256':file_sha256(path)},out/'progress.json')
    return path


def engine_hash():
    root=Path(__file__).resolve().parents[1]
    names=('training/relational.py','training/session.py','training/answers.py','modeling/language.py',
           'tokenization/bpe.py','artifacts/language.py','data/packing.py','infrastructure/runtime.py')
    return digest({p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in names})
