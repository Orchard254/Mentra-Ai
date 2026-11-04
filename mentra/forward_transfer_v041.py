"""Preregistered V0.41: paired repeat offset control + cycle3 forward transfer.

Run only --mode repeat-comparison and --mode cycle3-transfer. Stops per phase on
first joint T1/T2 unrestricted 95% at the 250-example grid, or at 20k.
Existing official/research weights, model.py, existing lessons not modified.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import math
import random
import statistics
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import MentraLM,ModelConfig
from .constant_position_offset_pilot_v039 import forward_with_offsets
from .sequence_rules_v040 import ALPHABET,generate,splits,validate_splits,audit,t2_train_pair_subset

SEEDS=(4101,4102,4103,4104,4105)
GRID=250;BATCH=25;CAP=20000;LR=.0005;PASS=.95
SYMBOL_IDS=torch.tensor([ord(c) for c in ALPHABET],dtype=torch.long)
CFG=ModelConfig(vocab_size=256,context_size=64,n_layers=2,n_heads=4,d_model=96,dropout=0.0)


def config()->dict:
    p=json.loads(Path('benchmarks/sequence_rules_preflight_thresholds.json').read_text())['v041']
    assert p['all_new_runs']['evaluation_grid_examples']==GRID
    assert p['all_new_runs']['batch_size']==BATCH
    assert p['all_new_runs']['train_examples_cap_per_phase']==CAP
    assert p['joint_threshold']['T1_unrestricted_accuracy_min']==PASS
    assert p['joint_threshold']['T2_unrestricted_accuracy_min']==PASS
    assert p['cycle3_forward_transfer']['train_total_lengths_including_answer']=='6..24'
    assert p['memorizer_gate']['cycle3_T1_expected_N']==29700
    return p


def build_cases(rule:str, symbols:list[str], lengths:range):
    result={}
    for total in lengths:
        rows=[]
        for word in symbols:
            full=generate(rule,word,total)
            evidence=audit(rule,full[:-1],full[-1])
            assert evidence['decision']=='KEPT',(rule,total,word,evidence)
            rows.append((full[:-1],full[-1]))
        x=torch.tensor([[ord(c) for c in text] for text,_ in rows],dtype=torch.long)
        y=torch.tensor([ord(ans) for _,ans in rows],dtype=torch.long)
        result[str(total)]=(x,y)
    return result


def score(model:MentraLM,cases:dict)->dict:
    model.eval();by_length={};n=u=r=v=0
    with torch.inference_mode():
        for length,(x,labels) in cases.items():
            logits,_=model(x)
            last=logits[:,-1,:]
            top=last.argmax(-1)
            restricted=SYMBOL_IDS[last.index_select(-1,SYMBOL_IDS).argmax(-1)]
            m=labels.numel()
            uc=int((top==labels).sum())
            rc=int((restricted==labels).sum())
            vc=int(torch.isin(top,SYMBOL_IDS).sum())
            by_length[length]={'n':m,'u':uc,'r':rc,'valid':vc}
            n+=m;u+=uc;r+=rc;v+=vc
    return {'n':n,'u':u,'r':r,'valid':v,'u_accuracy':u/n,'r_accuracy':r/n,
            'per_length':by_length}


def new_model(seed:int)->MentraLM:
    torch.manual_seed(seed)
    return MentraLM(CFG)


def t2_triplets(split,limit=24):
    picked=[]
    for c in ALPHABET:
        opts=sorted(v for v in split['train_cycle3'] if v[0]==c)
        assert len(opts)>=2
        picked+=opts[:2]
    assert len(set(picked))==limit
    assert {c for word in picked for c in word}==set(ALPHABET)
    assert set(picked).isdisjoint(split['heldout_cycle3'])
    return picked


def build_eval_cells(split):
    seen_pairs=t2_train_pair_subset(split)
    repeat={
      'T1':build_cases('repeat2',split['heldout_repeat'],range(5,25)),
      'T2':build_cases('repeat2',seen_pairs,range(48,65)),
      'T1xT2':build_cases('repeat2',split['heldout_repeat'],range(48,65))}
    seen_triples=t2_triplets(split)
    cycle={'T1':build_cases('cycle3',split['heldout_cycle3'],range(7,25)),
           'T2':build_cases('cycle3',seen_triples,range(48,65))}
    const={'T1':build_cases('constant',list(ALPHABET),range(5,25)),
           'T2':build_cases('constant',list(ALPHABET),range(48,65))}
    assert sum(y[0].size(0) for y in repeat['T1xT2'].values())==578
    assert sum(y[0].size(0) for y in cycle['T1'].values())==5940
    return repeat,cycle,const,seen_triples


def train_phase(model,seed:int,rule:str,train_symbols:list[str],eval_cells:dict,
                offsets:bool=True,keep_model:bool=False):
    assert rule in ('repeat2','cycle3','constant')
    opt=torch.optim.AdamW(model.parameters(),lr=LR)
    rng_seed=seed*937 if rule=='repeat2' else seed*1499+1234 if rule=='cycle3' else seed*1867+333
    rng=random.Random(rng_seed)
    min_total=6 if rule=='cycle3' else 4
    per_pos_grad=torch.zeros(64,dtype=torch.int64)
    curve=[];total_examples=0
    while total_examples<CAP:
        model.train()
        total=rng.randint(min_total,24)
        symbols=[rng.choice(train_symbols) for _ in range(BATCH)]
        seqs=[generate(rule,z,total) for z in symbols]
        x=torch.tensor([[ord(c) for c in z[:-1]] for z in seqs],dtype=torch.long)
        y=torch.tensor([[ord(c) for c in z[1:]] for z in seqs],dtype=torch.long)
        L=x.shape[1]
        # In BOTH repeat comparison arms, consume exactly the same offsets RNG
        # draws, even though the no-offset arm does not apply the offsets.
        off=torch.tensor([rng.randint(0,64-L) for _ in range(BATCH)],dtype=torch.long)
        if offsets: logits,_=forward_with_offsets(model,x,off)
        else: logits,_=model(x)
        masked=2 if rule=='cycle3' else 1 if rule=='repeat2' else 0
        loss=F.cross_entropy(logits[:,masked:,:].reshape(-1,256),y[:,masked:].reshape(-1))
        opt.zero_grad(set_to_none=True);loss.backward()
        per_pos_grad+=(model.position_embedding.weight.grad.abs().sum(-1)>0).to(torch.int64)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        total_examples+=BATCH
        if total_examples%GRID==0:
            t1=score(model,eval_cells['T1']);t2=score(model,eval_cells['T2'])
            passed=t1['u_accuracy']>=PASS and t2['u_accuracy']>=PASS
            point={'examples':total_examples,'train_batch_loss':float(loss.item()),
                   'T1_u':t1['u_accuracy'],'T1_r':t1['r_accuracy'],
                   'T2_u':t2['u_accuracy'],'T2_r':t2['r_accuracy'],
                   'passed_joint':passed}
            # Repeat extra cell, purely diagnostic (not used for selection).
            if 'T1xT2' in eval_cells:
                cross=score(model,eval_cells['T1xT2'])
                point.update({'T1xT2_u':cross['u_accuracy'],'T1xT2_r':cross['r_accuracy']})
            curve.append(point)
            print('RUN',rule,'offset',offsets,'seed',seed,'examples',total_examples,
                  'T1',f"{point['T1_u']:.3f}",'T2',f"{point['T2_u']:.3f}",
                  'cross',f"{point.get('T1xT2_u',float('nan')):.3f}",
                  'pass',passed,flush=True)
            if passed:break
    final={key:score(model,cases) for key,cases in eval_cells.items()}
    record={'seed':seed,'rule':rule,'offset':offsets,
        'train_examples':total_examples,
        'first_joint_threshold_examples':next((x['examples'] for x in curve if x['passed_joint']),None),
        'censored':not curve[-1]['passed_joint'],
        'curve':curve,'final_evaluation':final,
        'per_position_gradient_step_counts':per_pos_grad.tolist(),
        'positions_with_nonzero_gradients':int((per_pos_grad>0).sum()),
        'optimizer_reset_for_this_phase':True}
    return record,model


def mem_baseline(train,list_test,seed:int,rule:str):
    # No heldout pair/triple set key exists in training. Repeated draws use
    # exact train frequency fallback, without seeing any test answer.
    table={tuple(x) for x in train}
    assert set(tuple(x) for x in list_test).isdisjoint(table)
    rng=random.Random(seed*90091+len(rule))
    frequency=collections.Counter()
    for symbols in train:
        for n in range(6 if rule=='cycle3' else 5,25):
            seq=generate(rule,symbols,n)
            frequency[seq[-1]]+=1
    assert len(frequency)==12
    options=sorted(frequency)
    weights=[frequency[c] for c in options]
    lengths=range(7,25) if rule=='cycle3' else range(5,25)
    total=correct=0
    for symbols in list_test:
        for n in lengths:
            gold=generate(rule,symbols,n)[-1]
            pred=rng.choices(options,weights,k=1)[0]
            correct+=int(pred==gold)
            total+=1
    return {'seed':seed,'correct':correct,'n':total,'accuracy':correct/total}


def memo_gate(rows):
    n=sum(r['n'] for r in rows);correct=sum(r['correct'] for r in rows)
    chance=1/12;se=math.sqrt(chance*(1-chance)/n)
    return {'pooled_correct':correct,'pooled_n':n,'pooled_accuracy':correct/n,
            'chance':chance,'two_se_threshold':chance+2*se,'gate_pass':correct/n<=chance+2*se,
            'per_seed':rows}


def save(out,record):
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(record,indent=2)+'\n')


def run_repeat(out:Path,split,eval_repeat,p):
    if out.exists():raise FileExistsError(out)
    result={'version':'v0.41-repeat-offset-comparison',
           'protocol_sha256':hashlib.sha256(Path('benchmarks/sequence_rules_preflight_thresholds.json').read_bytes()).hexdigest(),
           'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'grid_examples':GRID,'train_examples_count':'all batch examples',
           'T1xT2_heldout_pair_long_sequences':True,
           'runs':{'offset':[],'nooffset':[]},
           'memorizer':memo_gate([mem_baseline(split['train_repeat'],split['heldout_repeat'],seed,'repeat2') for seed in SEEDS])}
    for seed in SEEDS:
        for offset in (True,False):
            model=new_model(seed)
            record,_=train_phase(model,seed,'repeat2',split['train_repeat'],eval_repeat,offsets=offset)
            result['runs']['offset' if offset else 'nooffset'].append(record)
            save(out,result)
    result['comparison']={arm:{'examples':[x['first_joint_threshold_examples'] for x in records],
           'T1xT2_final_unrestricted':[x['final_evaluation']['T1xT2']['u_accuracy'] for x in records]}
           for arm,records in result['runs'].items()}
    save(out,result)
    return result


def run_transfer(out:Path,split,eval_repeat,eval_cycle,eval_constant,seen_triples,p):
    if out.exists():raise FileExistsError(out)
    result={'version':'v0.41-cycle3-three-arm-forward-transfer',
           'protocol_sha256':hashlib.sha256(Path('benchmarks/sequence_rules_preflight_thresholds.json').read_bytes()).hexdigest(),
           'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'split':'benchmarks/v0.40_heldout_symbol_sets.json',
           'grid_examples':GRID,'cycle3_training_length':list(range(6,25)),
           'T1_heldout_triples':len(split['heldout_cycle3']),
           'T2_seen_triples':seen_triples,
           'memorizer':memo_gate([mem_baseline(split['train_cycle3'],split['heldout_cycle3'],seed,'cycle3') for seed in SEEDS]),
           'runs':{'A':[],'B':[],'C':[]}}
    for seed in SEEDS:
        for arm in ['A','B','C']:
            model=new_model(seed)
            pretrain=None
            if arm=='B':
                pretrain,model=train_phase(model,seed,'repeat2',split['train_repeat'],eval_repeat,offsets=True)
            elif arm=='C':
                pretrain,model=train_phase(model,seed,'constant',list(ALPHABET),eval_constant,offsets=True)
            # Same random sample stream per cycle3 training seed across A/B/C.
            run,model=train_phase(model,seed,'cycle3',split['train_cycle3'],eval_cycle,offsets=True)
            item={'seed':seed,'arm':arm,'pretraining_examples':pretrain['train_examples'] if pretrain else 0,
                  'pretraining_passed':None if pretrain is None else (not pretrain['censored']),
                  'pretraining_rule':None if pretrain is None else pretrain['rule'],
                  'pretrain':pretrain,'cycle3':run,
                  'total_examples':run['train_examples']+(pretrain['train_examples'] if pretrain else 0)}
            result['runs'][arm].append(item)
            save(out,result)
    xs={arm:[i['cycle3']['first_joint_threshold_examples'] for i in result['runs'][arm]]
        for arm in ['A','B','C']}
    if all(all(x is not None for x in vals) for vals in xs.values()):
        mean={k:statistics.mean(v) for k,v in xs.items()}
        sd={k:statistics.pstdev(v) for k,v in xs.items()}
        faster=sum(b<a for a,b in zip(xs['A'],xs['B']))
        result['comparison']={'cycle3_examples_to_threshold':xs,'means':mean,'population_sd':sd,
           'paired_seeds_B_faster_than_A':faster,
           'B_faster_by_more_than_max_sd':(mean['A']-mean['B'])>max(sd['A'],sd['B']),
           'formal_transfer_criterion_met':((mean['A']-mean['B'])>max(sd['A'],sd['B']) and faster>=4),
           'pretraining_examples':{arm:[v['pretraining_examples'] for v in result['runs'][arm]] for arm in ['A','B','C']}}
    else:
        result['comparison']={'cycle3_examples_to_threshold':xs,'formal_transfer_criterion_met':False,
             'reason':'One or more arms censored at 20k; do not impute exact learning times.'}
    save(out,result)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['repeat-comparison','cycle3-transfer'],required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    torch.set_num_threads(2)
    p=config();s=splits();validate_splits(s)
    frozen=json.loads(Path('benchmarks/v0.40_heldout_symbol_sets.json').read_text())
    for k in ('train_repeat','heldout_repeat','train_cycle3','heldout_cycle3'):
        assert frozen[k]==s[k],k
    r,c,const,seen=t = build_eval_cells(s)
    if a.mode=='repeat-comparison':run_repeat(a.out,s,r,p)
    else:run_transfer(a.out,s,r,c,const,seen,p)

if __name__=='__main__':main()
