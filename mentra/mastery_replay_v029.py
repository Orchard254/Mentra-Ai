"""V0.29: same one-pattern agent lesson, but balanced 50/50 old-skill replay.

Pairs with V0.28b (same source, seeds, data, optimizer, update budget).
Novel-event validation was exposed in V0.28b: it is a selection metric,
not independent evidence. Fresh independent confirmation is read *once* only
if both seeds pass the frozen training+validation+old-retention gate.
"""
from __future__ import annotations
import argparse, hashlib, json, random, time
from pathlib import Path
import torch
from .mastery_stage_v028 import (
    SOURCE, SOURCE_SHA, NAMES, OOD_NAMES, VERBS, SEEDS, BATCH, LR,
    MAX_STEPS, CHECKS, sha_json, digest, splits, example, validate_data,
    score, old_sentinels, retained,
)
from .copy_curriculum import make_splits
from .order_curriculum import build_dataset
from .qa_data import examples as qa_examples
from .semantic_factors_v025 import replay_batch
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .compositional_curriculum import load_model

VERSION='mentra-v0.29-agent-balanced-replay-v1'
NEW_PER_BLOCK=10


def training_step(seed,step):
    slot=(step-1)%20
    if slot<NEW_PER_BLOCK:
        rng=random.Random(seed*1091+step)
        train,_,_,_=splits()
        return ('new',[rng.randrange(len(train)) for _ in range(BATCH)])
    # Double old-skill replay without reusing the exact same historical minibatch:
    # V0.25 replay uses slots 15..19, so map slots 10..14 to distinct 15..19.
    proxy=step+25 if slot<15 else step
    assert (proxy-1)%20>=15
    return ('replay',proxy)


def protocol():
    validate_data()
    train,val,fin,ood=splits()
    p={
      'version':VERSION,'code_sha256':digest(__file__),
      'v028_source_code_sha256':digest(Path(__file__).with_name('mastery_stage_v028.py')),
      'source_checkpoint':SOURCE,'source_sha256':SOURCE_SHA,
      'seeds':SEEDS,'known_names':NAMES,'unseen_names':OOD_NAMES,'verbs':VERBS,
      'training':train,'validation_exposed':val,'previously_sealed_final':fin,'new_names_sealed':ood,
      'max_steps':MAX_STEPS,'checks':CHECKS,'batch_size':BATCH,'lr':LR,'gradient_clip':1.0,'cpu_threads':2,
      'treatment':'50% new single-skill agent updates, 20% earlier order, 20% QA, 10% copy, compared with V0.28b 75% new/25% old; same total steps and source.',
      'schedule_sha256':{str(s):sha_json([training_step(s,t) for t in range(1,MAX_STEPS+1)]) for s in SEEDS},
      'selection_gate':'At first of 80,160,240: train >=38/40, exposed validation >=22/24, each 8-item historical role and 12-item copy sentinel declines <=1 vs fixed source.',
      'final_gate':'Read independent final ONCE only if both seeds clear selection; require >=24/26 independent final and >=5/6 unseen-name stress in each seed. Do not tune to final if failed.',
      'checkpoint_policy':'Save research-only seed checkpoints iff every gate passed across both seeds; never modify official V0.3 or source.',
      'limitations':['Single active-syntax agent = first word, not true voice-invariant semantic agent.',
                     'Historical source model reused across both seeds; no independent initialized models.',
                     'Small old-skill sentinels, not comprehensive retention.',
                     'Original validation already exposed in V0.28b; it is not a fresh generalization claim.'],
      'official_promotion':False,
    }
    p['protocol_sha256']=sha_json(p)
    return p


def verify(p):
    if sha_json(p)!=sha_json(protocol()):raise ValueError('Frozen protocol/code/schedule changed')
    if p['protocol_sha256']!=sha_json({k:v for k,v in p.items() if k!='protocol_sha256'}):raise ValueError('Self-hash mismatch')
    if digest(SOURCE)!=SOURCE_SHA:raise ValueError('Historical source hash mismatch')


def run(frozen,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Refuse overwrite')
    verify(frozen)
    torch.set_num_threads(2)
    tok=ByteTokenizer()
    q=qa_examples(1327)
    cp=make_splits(202605)
    order,_=build_dataset(910)
    pools=dict(order=order['train'],order_val=order['val'],qa=q['train'],qa_val=q['val'],copy=cp['train'],copy_val=cp['val'])
    tr,val,_,_=splits()
    source=load_model(SOURCE,'cpu')
    baseline={'train':score(source,tok,tr),'validation':score(source,tok,val),'old_sentinels':old_sentinels(source,tok,pools)}
    result={}
    selected={}
    start=time.monotonic()
    for seed in SEEDS:
        random.seed(seed)
        torch.manual_seed(seed)
        model=load_model(SOURCE,'cpu')
        opt=torch.optim.AdamW(model.parameters(),lr=LR)
        history=[]
        picked=None
        for step in range(1,MAX_STEPS+1):
            tag,payload=training_step(seed,step)
            if tag=='new':x,y=qa_batch([example(tr[i]) for i in payload],tok,'cpu')
            else:x,y=replay_batch(seed,payload,pools,tok)
            model.train()
            _,loss=model(x,y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            if step in CHECKS:
                t=score(model,tok,tr)
                v=score(model,tok,val)
                old=old_sentinels(model,tok,pools)
                okay=retained(baseline['old_sentinels'],old)
                passed=t['correct']>=38 and v['correct']>=22 and okay
                history.append(dict(step=step,train=t,validation=v,retention_pass=okay,old_sentinels=old,gate_pass=passed,loss_last=round(float(loss.item()),6)))
                print('V0.29',seed,step,'train',t['correct'],'val',v['correct'],'old',okay,'gate',passed,flush=True)
                if passed:
                    picked=step
                    break
        result[str(seed)]={'selected_step':picked,'checks':history}
        if picked is not None:selected[str(seed)]=model
    both=len(selected)==len(SEEDS)
    final_scored=False
    if both:
        _,_,final,ood=splits()
        for seed in SEEDS:
            m=selected[str(seed)]
            result[str(seed)]['independent_final']=score(m,tok,final)
            result[str(seed)]['unseen_name_stress']=score(m,tok,ood)
        final_scored=True
    mastered=both and all(result[str(s)]['independent_final']['correct']>=24 and result[str(s)]['unseen_name_stress']['correct']>=5 for s in SEEDS)
    checkpoint_hashes={}
    if mastered:
        source_dict=torch.load(SOURCE,map_location='cpu',weights_only=True)
        target_dir=Path('checkpoints/research/v029')
        if target_dir.exists():raise FileExistsError('Research checkpoint dir already exists')
        target_dir.mkdir(parents=True)
        for seed in SEEDS:
            f=target_dir/f'mentra-v029-agent-seed{seed}.pt'
            obj=dict(source_dict)
            obj['model']=selected[str(seed)].state_dict()
            obj['research_stage']=VERSION
            obj['source_sha256']=SOURCE_SHA
            torch.save(obj,f)
            checkpoint_hashes[str(seed)]=digest(f)
    if digest(SOURCE)!=SOURCE_SHA:raise RuntimeError('Historical source unexpectedly modified')
    payload=dict(version=VERSION,protocol_sha256=frozen['protocol_sha256'],source_sha256=SOURCE_SHA,
       baseline=baseline,results=result,selection_gate_both=both,final_examined=final_scored,
       stage1_mastered=mastered,checkpoint_hashes=checkpoint_hashes,no_official_promotion=True,
       seconds=round(time.monotonic()-start,3))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    return payload


def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze',type=Path)
    g.add_argument('--protocol',type=Path)
    p.add_argument('--output',type=Path,default=Path('benchmarks/v0.29_agent_balanced_replay.json'))
    a=p.parse_args()
    if a.freeze:
        if a.freeze.exists():raise FileExistsError(a.freeze)
        s=protocol()
        a.freeze.write_text(json.dumps(s,indent=2)+'\n')
        print('FROZEN',s['protocol_sha256'])
    else:
        print('DONE',run(json.loads(a.protocol.read_text()),a.output)['stage1_mastered'])

if __name__=='__main__':main()
