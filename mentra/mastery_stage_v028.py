"""V0.28: single-pattern mastery gate, not multi-pattern or autonomous questions.

Teach *agent extraction in short active statements only*. A stage can graduate
only if it transfers to unseen entity/action combinations, passes historical
retention sentinels and then independently verifies on a sealed final split.
All decisions and budgets are frozen before training. No research weights saved.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from .compositional_curriculum import load_model
from .copy_curriculum import make_splits
from .order_curriculum import build_dataset
from .position_probe_v023 import SOURCE, SOURCE_SHA, old_sentinels
from .qa_data import QAExample, examples as qa_examples
from .semantic_factors_v025 import replay_batch
from .syntax_curriculum import batched_answers
from .teach import qa_batch
from .tokenizer import ByteTokenizer

VERSION='mentra-v0.28b-agent-single-pattern-mastery-v1'
NAMES=('kavi','lenu','mari','peto','sula','tobi')
OOD_NAMES=('zemi','qalu')
VERBS=('hit','cut','hurt')
SEEDS=(2801,2802)
BATCH=16
LR=0.0001
MAX_STEPS=240
CHECKS=(80,160,240)
NEW_PER_BLOCK=15


def sha_json(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def splits():
    # Split unordered entity+verb triples BEFORE expanding role reversals.
    universe=[(NAMES[i],NAMES[j],v) for i in range(len(NAMES))
              for j in range(i+1,len(NAMES)) for v in VERBS]
    rng=random.Random(280028)
    rng.shuffle(universe)
    base_train=universe[:20]
    base_val=universe[20:32]
    base_final=universe[32:]
    def oriented(xs):
        return tuple(y for a,b,v in xs for y in ((a,b,v),(b,a,v)))
    train,val,final=map(oriented,(base_train,base_val,base_final))
    new_name=oriented(((OOD_NAMES[0],NAMES[0],VERBS[0]),
                       (NAMES[1],OOD_NAMES[1],VERBS[1]),
                       (OOD_NAMES[1],OOD_NAMES[0],VERBS[2])))
    return train,val,final,new_name


def example(triple):
    a,b,v=triple
    sentence=f'{a} {v} {b}.'
    e=QAExample(sentence+'\nAgent? ',a,'agent',sentence)
    if len((e.prompt+e.answer+'\n').encode())>65:
        raise ValueError('64-token context exceeded')
    return e


def validate_data():
    tr,val,final,ood=splits()
    assert (len(tr),len(val),len(final),len(ood))==(40,24,26,6)
    all_seen=set(NAMES)
    assert {x for t in tr for x in t[:2]}==all_seen
    assert {v for *_,v in tr}==set(VERBS)
    assert set(OOD_NAMES).isdisjoint(all_seen)
    for items in (tr,val,final,ood):
        for a,b,v in items:
            assert (b,a,v) in items
            example((a,b,v))
    canonical=lambda items:{(frozenset((a,b)),v) for a,b,v in items}
    assert not canonical(tr)&canonical(val)
    assert not canonical(tr)&canonical(final)
    assert not canonical(val)&canonical(final)
    assert len({example(x).sentence for x in (*tr,*val,*final,*ood)})==96
    return True


def spec_for(seed,step):
    rng=random.Random(seed*1091+step)
    slot=(step-1)%20
    if slot<NEW_PER_BLOCK:
        train,_,_,_=splits()
        return {'type':'new','indices':[rng.randrange(len(train)) for _ in range(BATCH)]}
    return {'type':'replay','step':step}


def protocol():
    validate_data()
    train,val,final,ood=splits()
    p={
       'version':VERSION,'code_sha256':digest(__file__),
       'source_checkpoint':SOURCE,'source_sha256':SOURCE_SHA,
       'pattern':'In an active 3-token synthetic sentence, return the agent (first entity), not the patient',
       'names':NAMES,'unseen_names':OOD_NAMES,'verbs':VERBS,
       'train':train,'validation':val,'sealed_final':final,'sealed_new_names':ood,
       'seeds':SEEDS,'max_steps':MAX_STEPS,'checks':CHECKS,
       'batch_size':BATCH,'optimizer':'AdamW','lr':LR,'grad_clip':1.0,'cpu_threads':2,
       'schedule_sha256':{str(s):sha_json([spec_for(s,step) for step in range(1,MAX_STEPS+1)]) for s in SEEDS},
       'replay':'75% agent training, 10% earlier order, 10% old QA, 5% copying; fixed old sentinels',
       'gate':'First fixed check with train >=38/40, disjoint validation >=22/24, and no previous sentinel declines >1 correct each role/copy. If both seeds pass, score sealed final once.',
       'confirmation':'Each seed sealed final >=24/26 and new-name stress >=5/6 before new skill allowed; no adaptivity based on final.',
       'fairness':'both optimizer seeds share same historical V0.10 weights, so results do not establish initialization robustness',
       'limitations':['Single active synthetic template; agent equals first entity, not yet abstract semantic role.',
                       'Known synthetic verbs and very small split; success would not establish natural-language understanding.',
                       'Older-skill sentinel is not full retention gate and may miss regressions.',
                       'Validation is inspected for curriculum progression; final remains unexamined unless both seeds pass.'],
       'no_official_promotion':True,'no_weights_saved':True,
    }
    p['protocol_sha256']=sha_json(p)
    return p


def verify(frozen):
    if sha_json(frozen)!=sha_json(protocol()):
        raise ValueError('Protocol/code/schedule mismatch')
    if frozen['protocol_sha256']!=sha_json({k:v for k,v in frozen.items() if k!='protocol_sha256'}):
        raise ValueError('Protocol self-hash mismatch')
    if digest(SOURCE)!=SOURCE_SHA:
        raise ValueError('Wrong historical source checkpoint')


def score(model,token,events):
    rows=[example(t) for t in events]
    outputs=batched_answers(model,[r.prompt for r in rows],token,limit=9,batch_size=32)
    n=sum(y==r.answer for y,r in zip(outputs,rows))
    return {'correct':n,'total':len(rows)}


def sentinel_numbers(x):
    def fraction(s):
        if isinstance(s, int):
            return s, 12  # Historical copy sentinel scores 12 fixed items.
        a,b=s.split('/')
        return int(a),int(b)
    return {**{f'order.{k}':fraction(v) for k,v in x['order'].items()},
            **{f'qa.{k}':fraction(v) for k,v in x['qa'].items()},
            'copy':fraction(x['copy'])}


def retained(before,after):
    old,new=sentinel_numbers(before),sentinel_numbers(after)
    return all(new[k][1]==v[1] and new[k][0]>=v[0]-1 for k,v in old.items())


def run(frozen,out_path):
    out_path=Path(out_path)
    if out_path.exists():
        raise FileExistsError(out_path)
    verify(frozen)
    torch.set_num_threads(2)
    tok=ByteTokenizer()
    q=qa_examples(1327)
    cp=make_splits(202605)
    order,_=build_dataset(910)
    pools=dict(order=order['train'],order_val=order['val'],qa=q['train'],qa_val=q['val'],copy=cp['train'],copy_val=cp['val'])
    train,val,_,_=splits()
    baseline=load_model(SOURCE,'cpu')
    baseline_train=score(baseline,tok,train)
    baseline_val=score(baseline,tok,val)
    baseline_old=old_sentinels(baseline,tok,pools)
    results={}
    selected={}
    begin=time.monotonic()
    for seed in SEEDS:
        random.seed(seed)
        torch.manual_seed(seed)
        model=load_model(SOURCE,'cpu')
        opt=torch.optim.AdamW(model.parameters(),lr=LR)
        history=[]
        chosen=None
        for step in range(1,MAX_STEPS+1):
            spec=spec_for(seed,step)
            if spec['type']=='new':
                rows=[example(train[i]) for i in spec['indices']]
                x,y=qa_batch(rows,tok,'cpu')
            else:
                x,y=replay_batch(seed,step,pools,tok)
            model.train()
            _,loss=model(x,y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            if step in CHECKS:
                t=score(model,tok,train)
                v=score(model,tok,val)
                old=old_sentinels(model,tok,pools)
                keep=retained(baseline_old,old)
                pass_gate=t['correct']>=38 and v['correct']>=22 and keep
                history.append(dict(step=step,train=t,validation=v,retained=keep,old_sentinels=old,meets_gate=pass_gate,loss_last_step=round(float(loss.item()),6)))
                print('V0.28',seed,step,'train',t['correct'],'/40','val',v['correct'],'/24','retained',keep,'gate',pass_gate,flush=True)
                if pass_gate:
                    chosen=step
                    break
        results[str(seed)]={'checks':history,'selected_step':chosen}
        if chosen is not None:
            selected[str(seed)]=model
    qualified=len(selected)==len(SEEDS)
    final_read=False
    if qualified:
        _,_,final,ood=splits()
        for seed in SEEDS:
            m=selected[str(seed)]
            results[str(seed)]['sealed_final']=score(m,tok,final)
            results[str(seed)]['new_name_stress']=score(m,tok,ood)
        final_read=True
    can_advance=qualified and all(results[str(s)]['sealed_final']['correct']>=24 and results[str(s)]['new_name_stress']['correct']>=5 for s in SEEDS)
    assert digest(SOURCE)==SOURCE_SHA
    payload={
      'version':VERSION,'protocol_sha256':frozen['protocol_sha256'],
      'source_sha256':SOURCE_SHA,'baseline':{'train':baseline_train,'validation':baseline_val,'old_sentinels':baseline_old},
      'results':results,'passed_validation_in_both_seeds':qualified,
      'sealed_final_examined':final_read,'stage1_mastered':can_advance,
      'next_stage_authorized':can_advance,'no_model_weights_saved':True,'no_official_promotion':True,
      'elapsed_seconds':round(time.monotonic()-begin,3),
    }
    out_path.parent.mkdir(parents=True,exist_ok=True)
    out_path.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    return payload


def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze',type=Path)
    group.add_argument('--protocol',type=Path)
    ap.add_argument('--output',type=Path,default=Path('benchmarks/v0.28_agent_mastery.json'))
    args=ap.parse_args()
    if args.freeze:
        if args.freeze.exists():raise FileExistsError(args.freeze)
        p=protocol()
        args.freeze.parent.mkdir(parents=True,exist_ok=True)
        args.freeze.write_text(json.dumps(p,indent=2)+'\n',encoding='utf-8')
        print('FROZEN',p['protocol_sha256'])
    else:
        print('DONE',run(json.loads(args.protocol.read_text()),args.output)['stage1_mastered'])

if __name__=='__main__':main()
