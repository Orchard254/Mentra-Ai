"""ONLY authorized synthetic test: constant-rule length extrapolation.

Scratch model; no modifications to Mentra model.py, existing checkpoints, or lessons.
Forwards via existing modules with per-sample absolute positional offsets.
Train total sample length <=24 including next-byte answer; test 48..64.
All 64 embedding rows must receive actual nonzero training gradients.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
from pathlib import Path
import torch
from torch.nn import functional as F
from mentra.model import MentraLM, ModelConfig
from .sequence_rule_ambiguity_preflight import ALPHABET, MIN_PREFIX_LENGTH, audit, generate

SEEDS=(4101,4102,4103,4104,4105)
TRAIN_TOTAL_RANGE=(4,24)
TEST_TOTAL_RANGE=(48,64)
STEPS=240
BATCH_SIZE=32
LR=0.0005
MAX_CONTEXT=64

def forward_with_offsets(model:MentraLM,tokens:torch.Tensor,offsets:torch.Tensor):
    """Isolated equivalent of model.forward with externally supplied positions."""
    batch,length=tokens.shape
    positions=offsets[:,None]+torch.arange(length,device=tokens.device)[None,:]
    assert int(positions.min())>=0 and int(positions.max())<MAX_CONTEXT
    h=model.token_embedding(tokens)+model.position_embedding(positions)
    return model.head(model.final_norm(model.blocks(h))),positions


def train_one(seed:int):
    torch.manual_seed(seed)
    rng=random.Random(seed*937)
    model=MentraLM(ModelConfig(vocab_size=256,context_size=64,n_layers=2,n_heads=4,d_model=96,dropout=0.0))
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR)
    hit=torch.zeros(64,dtype=torch.long)
    gradient_hit=torch.zeros(64,dtype=torch.long)
    counts={letter:0 for letter in ALPHABET}
    last_loss=None
    for step in range(STEPS):
        total=rng.randint(*TRAIN_TOTAL_RANGE)
        length=total-1
        chosen=[rng.choice(ALPHABET) for _ in range(BATCH_SIZE)]
        for c in chosen: counts[c]+=1
        x=torch.tensor([[ord(c)]*length for c in chosen],dtype=torch.long)
        y=x.clone()
        offsets=torch.tensor([rng.randint(0,MAX_CONTEXT-length) for _ in range(BATCH_SIZE)])
        model.train();optimize=True
        logits,positions=forward_with_offsets(model,x,offsets)
        hit.index_add_(0,positions.flatten().cpu(),torch.ones(positions.numel(),dtype=torch.long))
        loss=F.cross_entropy(logits.reshape(-1,256),y.flatten())
        optimizer.zero_grad(set_to_none=True);loss.backward()
        grad=model.position_embedding.weight.grad
        gradient_hit+=(grad.abs().sum(dim=-1)>0).to(dtype=torch.long)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        last_loss=float(loss.item())
    model.eval()
    # Fail rather than claim full positional exposure when unused/zero gradients.
    assert bool((hit>0).all()), f"Unvisited positional rows: {(hit==0).nonzero().flatten().tolist()}"
    assert bool((gradient_hit>0).all()),f"No gradient for rows: {(gradient_hit==0).nonzero().flatten().tolist()}"
    by_length={}; total_correct_unrestricted=0; total_correct_restricted=0;total_valid=0;total_n=0
    indices=torch.tensor([ord(c) for c in ALPHABET])
    with torch.inference_mode():
        for total in range(TEST_TOTAL_RANGE[0],TEST_TOTAL_RANGE[1]+1):
            n=total-1  # Prefix length; answer is last of total symbols
            assert n>=MIN_PREFIX_LENGTH['constant']
            cases=[]
            for c in ALPHABET:
                full=generate('constant',c,total)
                evidence=audit(full[:-1],'constant',full[-1])
                assert evidence['decision']=='KEPT'
                cases.append((full[:-1],full[-1]))
            x=torch.tensor([[ord(c)]*n for c in ALPHABET])
            # Standard inference at absolute positions 0..n-1.
            logits,_=forward_with_offsets(model,x,torch.zeros(len(ALPHABET),dtype=torch.long))
            pred=logits[:,-1,:].argmax(-1)
            restricted=indices[logits[:,-1,:].index_select(-1,indices).argmax(-1)]
            gold=indices
            unrestricted_correct=int((pred==gold).sum());restricted_correct=int((restricted==gold).sum())
            valid=int(torch.isin(pred,indices).sum())
            by_length[str(total)]={'unrestricted':unrestricted_correct,'restricted':restricted_correct,
                                   'valid_output':valid,'n':len(ALPHABET)}
            total_correct_unrestricted+=unrestricted_correct
            total_correct_restricted+=restricted_correct
            total_valid+=valid;total_n+=len(ALPHABET)
    return {'seed':seed,'steps':STEPS,'last_loss':round(last_loss,6),
            'position_token_exposure_min':int(hit.min()),'position_token_exposure_max':int(hit.max()),
            'position_gradient_steps_min':int(gradient_hit.min()),
            'position_gradient_steps_max':int(gradient_hit.max()),
            'all_64_positions_visited_and_nonzero_gradient':True,
            'train_symbol_counts':counts,'by_test_total_length':by_length,
            'totals':{'unrestricted_correct':total_correct_unrestricted,
                      'restricted_correct':total_correct_restricted,
                      'valid':total_valid,'n':total_n},
            'trained_model_weights_saved':False}


def run(output:Path):
    if output.exists():raise FileExistsError(output)
    torch.set_num_threads(2)
    start_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    runs=[]
    for s in SEEDS:
        r=train_one(s);runs.append(r)
        print('PILOT',s,'unrestricted',r['totals']['unrestricted_correct'],'/',r['totals']['n'],
              'restricted',r['totals']['restricted_correct'],'/',r['totals']['n'],
              'min_position_grad_steps',r['position_gradient_steps_min'],flush=True)
    obj={'version':'constant-offset-isolated-pilot-v1','code_sha256':start_sha,
         'training_lengths_including_target':list(TRAIN_TOTAL_RANGE),
         'test_lengths_including_target':list(TEST_TOTAL_RANGE),
         'symbol_alphabet':ALPHABET,'optimizer':'AdamW','lr':LR,'seeds':list(SEEDS),
         'model_source':'random initialization, same MentraLM architecture, no prior weights',
         'position_offset':'per sample independent uniform integer from 0..64-input_length',
         'architecture_changed':False,'original_model_code_changed':False,
         'existing_model_forward_supports_offset':False,'isolated_harness_forward_changed':True,
         'runs':runs}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(obj,indent=2)+'\n')
    return obj

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.output)
