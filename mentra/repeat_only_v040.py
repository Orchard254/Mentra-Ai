"""V0.40 scratch REPEAT-only learning curve with T1 held-out pairs and T2 48..64.

No frozen model weights, cycles, successor, composite data, or curriculum training.
Evaluation every EXACT 500 training examples; fixed cap, optional stop only when
unrestricted held-out T1 and seen-combination T2 both exceed 95%.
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
from mentra.model import MentraLM,ModelConfig
from .constant_position_offset_pilot_v039 import forward_with_offsets
from .sequence_rules_v040 import (
 ALPHABET,TRAIN_TOTAL_LENGTHS,T1_TOTAL_LENGTHS,T2_TOTAL_LENGTHS,
 generate,audit,splits,t2_train_pair_subset,validate_splits)

SEEDS=(4101,4102,4103,4104,4105)
BATCH=25
EVAL_EVERY_EXAMPLES=500
MAX_EXAMPLES=20000
LR=0.0005
PASS=0.95
assert EVAL_EVERY_EXAMPLES%BATCH==0 and MAX_EXAMPLES%EVAL_EVERY_EXAMPLES==0
TOKENS=torch.tensor([ord(c) for c in ALPHABET],dtype=torch.long)


def examples_for(test_pairs:list[str],total_lengths):
    return {str(n):[(seq[:-1],seq[-1]) for pair in test_pairs
                  for seq in [generate('repeat2',pair,n)] ]
            for n in total_lengths}


def validate_examples(cases:dict):
    discarded=[]
    for total,rows in cases.items():
        for prefix,answer in rows:
            finding=audit('repeat2',prefix,answer)
            if finding['decision']!='KEPT':discarded.append([total,prefix,answer,finding])
    assert not discarded,discarded[:3]
    return len(discarded)


def evaluate(model:MentraLM,cases:dict):
    model.eval();scores={};total_u=total_r=total_valid=n_total=0
    with torch.inference_mode():
        for total,rows in cases.items():
            x=torch.tensor([[ord(c) for c in prefix] for prefix,_ in rows],dtype=torch.long)
            labels=torch.tensor([ord(y) for _,y in rows],dtype=torch.long)
            logits,_=model(x)
            last=logits[:,-1,:]
            u=last.argmax(-1)
            r=TOKENS[last.index_select(-1,TOKENS).argmax(-1)]
            correct_u=int((u==labels).sum());correct_r=int((r==labels).sum())
            valid=int(torch.isin(u,TOKENS).sum())
            scores[total]={'n':len(rows),'unrestricted_correct':correct_u,
                           'restricted_correct':correct_r,'valid_output':valid,
                           'unrestricted_accuracy':correct_u/len(rows),
                           'restricted_accuracy':correct_r/len(rows)}
            total_u+=correct_u;total_r+=correct_r;total_valid+=valid;n_total+=len(rows)
    return {'per_total_length':scores,
            'totals':{'n':n_total,'unrestricted_correct':total_u,
                     'restricted_correct':total_r,'valid_output':total_valid,
                     'unrestricted_accuracy':total_u/n_total,
                     'restricted_accuracy':total_r/n_total}}


def build_memorizer(train_pairs:list[str]):
    """(ordered symbol pair, prefix parity) -> observed next byte, empirical fallback."""
    table={};frequencies=collections.Counter()
    for pair in train_pairs:
        for total in TRAIN_TOTAL_LENGTHS:
            sequence=generate('repeat2',pair,total)
            prefix,answer=sequence[:-1],sequence[-1]
            key=(prefix[:2],len(prefix)%2)
            if key in table:assert table[key]==answer
            table[key]=answer
            frequencies[answer]+=1
    assert set(frequencies)==set(ALPHABET)
    return table,frequencies


def eval_memorizer(table,freq,cases,seed):
    """Independent fallback draw per case from empirical distribution (train only)."""
    rng=random.Random(seed+909209)
    vals=sorted(freq)
    weights=[freq[v] for v in vals]
    by_length={};correct=total=0
    seen=unseen=0
    for length,rows in cases.items():
        c=0
        for prefix,target in rows:
            key=(prefix[:2],len(prefix)%2)
            if key in table:
                pred=table[key];seen+=1
            else:
                pred=rng.choices(vals,weights,k=1)[0];unseen+=1
            c+=int(pred==target)
        by_length[length]={'correct':c,'n':len(rows)}
        correct+=c;total+=len(rows)
    return {'correct':correct,'n':total,'accuracy':correct/total,'seen_keys':seen,
            'unseen_keys':unseen,'per_total_length':by_length,
            'unrestricted_accuracy':correct/total,'restricted_accuracy':correct/total}


def train_seed(seed,train_pairs,t1,t2):
    torch.manual_seed(seed)
    rng=random.Random(seed*937)
    model=MentraLM(ModelConfig(vocab_size=256,context_size=64,n_layers=2,n_heads=4,d_model=96,dropout=0.0))
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR)
    exposures=torch.zeros(64,dtype=torch.long)
    gradient_steps=torch.zeros(64,dtype=torch.long)
    curve=[];examples_seen=0
    while examples_seen<MAX_EXAMPLES:
        model.train()
        total=rng.choice(tuple(TRAIN_TOTAL_LENGTHS))
        pairs=[rng.choice(train_pairs) for _ in range(BATCH)]
        sequences=[generate('repeat2',pair,total) for pair in pairs]
        x=torch.tensor([[ord(c) for c in s[:-1]] for s in sequences],dtype=torch.long)
        y=torch.tensor([[ord(c) for c in s[1:]] for s in sequences],dtype=torch.long)
        L=x.shape[1]
        offs=torch.tensor([rng.randrange(65-L) for _ in pairs],dtype=torch.long)
        logits,pos=forward_with_offsets(model,x,offs)
        exposures.index_add_(0,pos.flatten(),torch.ones(pos.numel(),dtype=torch.long))
        # First next-token target for AB has no unique rule-based answer until B is observed.
        # Drop position 0's irreducibly ambiguous loss, retain all later next-byte losses.
        loss=F.cross_entropy(logits[:,1:,:].reshape(-1,256),y[:,1:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_steps+=(model.position_embedding.weight.grad.abs().sum(-1)>0).long()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        examples_seen+=BATCH
        if examples_seen%EVAL_EVERY_EXAMPLES==0:
            first=evaluate(model,t1)
            second=evaluate(model,t2)
            point={'examples':examples_seen,'loss':round(float(loss.item()),6),
                   'T1':first,'T2':second,
                   'joint_unrestricted_pass':first['totals']['unrestricted_accuracy']>=PASS and second['totals']['unrestricted_accuracy']>=PASS}
            curve.append(point)
            print('REPEAT',seed,examples_seen,
                  'T1u',round(first['totals']['unrestricted_accuracy'],4),
                  'T1r',round(first['totals']['restricted_accuracy'],4),
                  'T2u',round(second['totals']['unrestricted_accuracy'],4),
                  'T2r',round(second['totals']['restricted_accuracy'],4),
                  'pass',point['joint_unrestricted_pass'],flush=True)
            if point['joint_unrestricted_pass']:break
    assert examples_seen==curve[-1]['examples']
    assert bool((exposures>0).all()),'Not all positional embeddings visited'
    assert bool((gradient_steps>0).all()),'Some positional embeddings received zero gradient'
    return {'seed':seed,'examples_trained':examples_seen,
       'first_joint_unrestricted_threshold_examples':next((x['examples'] for x in curve if x['joint_unrestricted_pass']),None),
       'censored_at_examples':MAX_EXAMPLES,
       'full_learning_curve':curve,
       'position_exposure_counts':exposures.tolist(),
       'position_gradient_step_counts':gradient_steps.tolist(),
       'minimum_position_gradient_step_count':int(gradient_steps.min()),
       'all_64_positions_received_gradient':True,
       'weights_saved':False}


def run(output:Path,split_path:Path,protocol_path:Path):
    if output.exists():raise FileExistsError(output)
    torch.set_num_threads(2)
    assert protocol_path.exists() and split_path.exists()
    proto=json.loads(protocol_path.read_text())
    assert proto['v040']['repeat_only']['max_examples_per_seed']==MAX_EXAMPLES
    assert proto['v040']['repeat_only']['learning_curve_interval_examples']==EVAL_EVERY_EXAMPLES
    assert proto['v040']['repeat_only']['pass_accuracy_unrestricted']==PASS
    assert proto['v040']['repeat_only']['num_seeds']==5
    s=splits();validate_splits(s)
    declared=json.loads(split_path.read_text())
    for k in ['train_repeat','heldout_repeat','heldout_unordered_pairs','heldout_unordered_triples','t2_seen_repeat_pairs']:
        assert declared[k]==(t2_train_pair_subset(s) if k=='t2_seen_repeat_pairs' else s[k]),k
    t1=examples_for(s['heldout_repeat'],T1_TOTAL_LENGTHS)
    t2=examples_for(t2_train_pair_subset(s),T2_TOTAL_LENGTHS)
    d1=validate_examples(t1);d2=validate_examples(t2)
    assert len(t1)==20 and len(t2)==17
    memo,freq=build_memorizer(s['train_repeat'])
    memo_runs=[{'seed':seed,**eval_memorizer(memo,freq,t1,seed)} for seed in SEEDS]
    pooled_c=sum(x['correct'] for x in memo_runs);pooled_n=sum(x['n'] for x in memo_runs)
    chance=1/len(ALPHABET)
    se=math.sqrt(chance*(1-chance)/pooled_n)
    cutoff=chance+2*se
    assert abs(proto['v040']['memorizer']['pooled_null_chance']-chance)<1e-12
    assert abs(proto['v040']['memorizer']['expected_pooled_n']-pooled_n)<1e-12
    result={'version':'v0.40-repeat-only-scratch-v1',
       'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'protocol_sha256_at_run':hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
       'symbol_split_sha256_at_run':hashlib.sha256(split_path.read_bytes()).hexdigest(),
       'alphabet':ALPHABET,'train_pair_count':len(s['train_repeat']),
       'T1_heldout_ordered_pairs':s['heldout_repeat'],'T2_seen_ordered_pairs':t2_train_pair_subset(s),
       'T1_test_lengths_including_answer':list(T1_TOTAL_LENGTHS),
       'T2_test_lengths_including_answer':list(T2_TOTAL_LENGTHS),
       'T1_cases_per_seed':sum(map(len,t1.values())),
       'T2_cases_per_seed':sum(map(len,t2.values())),
       'discarded_ambiguity_T1':d1,'discarded_ambiguity_T2':d2,
       'train_first_token_loss_masked_as_ambiguous':True,
       'position_random_offsets':True,
       'training_rules':['repeat2'],'training_updates_existing_weights':False,
       'scratch_weights_saved':False,
       'restricted_chance':chance,'unrestricted_chance':1/256,
       'memorizer':{
          'type':'ordered-pair-plus-parity exact lookup with train-frequency fallback',
          'per_seed':memo_runs,'pooled_correct':pooled_c,'pooled_n':pooled_n,
          'pooled_accuracy':pooled_c/pooled_n,
          'null_binomial_SE':se,'cutoff_chance_plus_two_SE':cutoff,
          'gate_pass':pooled_c/pooled_n<=cutoff},
       'runs':[]}
    for seed in SEEDS:
        run=train_seed(seed,s['train_repeat'],t1,t2)
        result['runs'].append(run)
        # Partial raw checkpoint progress for resilience; no trained weights are stored.
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(result,indent=2)+'\n')
    reached=[r['first_joint_unrestricted_threshold_examples'] for r in result['runs']]
    result['summary']={
      'examples_to_threshold_per_seed':reached,
      'examples_to_threshold_mean':statistics.mean(reached) if all(x is not None for x in reached) else None,
      'examples_to_threshold_population_sd':statistics.pstdev(reached) if all(x is not None for x in reached) else None,
      'censored_seeds':[r['seed'] for r in result['runs'] if r['first_joint_unrestricted_threshold_examples'] is None],
      'final_accuracy':{key:{'unrestricted_mean':statistics.mean(r['full_learning_curve'][-1][key]['totals']['unrestricted_accuracy'] for r in result['runs']),
             'unrestricted_sd':statistics.pstdev(r['full_learning_curve'][-1][key]['totals']['unrestricted_accuracy'] for r in result['runs']),
             'restricted_mean':statistics.mean(r['full_learning_curve'][-1][key]['totals']['restricted_accuracy'] for r in result['runs']),
             'restricted_sd':statistics.pstdev(r['full_learning_curve'][-1][key]['totals']['restricted_accuracy'] for r in result['runs'])} for key in ['T1','T2']}}
    output.write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--split-path',type=Path,default=Path('benchmarks/v0.40_heldout_symbol_sets.json'))
    parser.add_argument('--protocol-path',type=Path,default=Path('benchmarks/sequence_rules_preflight_thresholds.json'))
    args=parser.parse_args();run(args.output,args.split_path,args.protocol_path)
