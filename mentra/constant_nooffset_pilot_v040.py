"""V0.40 paired constant ablation: repeat V0.39, disable ONLY positional offset.

Same model seeds, sample RNG consumption, alphabets, lengths, steps, batch size,
optimizer, and output probes as V0.39 offset treatment. Existing weights/code untouched.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
from pathlib import Path
import torch
from torch.nn import functional as F
from mentra.model import MentraLM,ModelConfig
from .constant_position_offset_pilot_v039 import SEEDS,TRAIN_TOTAL_RANGE,TEST_TOTAL_RANGE,STEPS,BATCH_SIZE,LR,MAX_CONTEXT
from .sequence_rule_ambiguity_preflight import ALPHABET,MIN_PREFIX_LENGTH,audit,generate


def train_one(seed:int):
    torch.manual_seed(seed)
    rng=random.Random(seed*937)
    model=MentraLM(ModelConfig(vocab_size=256,context_size=64,n_layers=2,n_heads=4,d_model=96,dropout=0.0))
    opt=torch.optim.AdamW(model.parameters(),lr=LR)
    hit=torch.zeros(64,dtype=torch.long)
    gradient_hit=torch.zeros(64,dtype=torch.long)
    train_symbols={c:0 for c in ALPHABET}
    last_loss=None
    for step in range(STEPS):
        total=rng.randint(*TRAIN_TOTAL_RANGE)
        length=total-1
        chosen=[rng.choice(ALPHABET) for _ in range(BATCH_SIZE)]
        for c in chosen:train_symbols[c]+=1
        x=torch.tensor([[ord(c)]*length for c in chosen],dtype=torch.long)
        y=x.clone()
        # Consume exactly the RNG draws that the offset arm consumed, keeping
        # *sample identity and order identical* between experimental arms.
        discarded_offsets=[rng.randint(0,MAX_CONTEXT-length) for _ in range(BATCH_SIZE)]
        assert len(discarded_offsets)==BATCH_SIZE
        positions=torch.arange(length)
        hit.index_add_(0,positions,torch.full((length,),BATCH_SIZE,dtype=torch.long))
        model.train()
        logits,loss=model(x,y)  # Original model forward, positions 0..L-1.
        assert loss is not None
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=model.position_embedding.weight.grad
        gradient_hit+=(grad.abs().sum(dim=-1)>0).to(dtype=torch.long)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        last_loss=float(loss.item())
    assert bool((hit[23:]==0).all())
    assert bool((gradient_hit[23:]==0).all())
    model.eval()
    idx=torch.tensor([ord(c) for c in ALPHABET]);by_length={}
    with torch.inference_mode():
        for total in range(TEST_TOTAL_RANGE[0],TEST_TOTAL_RANGE[1]+1):
            prefix_len=total-1
            for c in ALPHABET:
                full=generate('constant',c,total)
                assert audit(full[:-1],'constant',full[-1])['decision']=='KEPT'
            x=torch.tensor([[ord(c)]*prefix_len for c in ALPHABET],dtype=torch.long)
            logits,_=model(x)
            final=logits[:,-1,:]
            u=final.argmax(-1)
            r=idx[final.index_select(-1,idx).argmax(-1)]
            by_length[str(total)]={'unrestricted_correct':int((u==idx).sum()),
                  'restricted_correct':int((r==idx).sum()),
                  'valid_output':int(torch.isin(u,idx).sum()),'n':len(ALPHABET)}
    return {'seed':seed,'steps':STEPS,'last_loss':round(last_loss,6),
      'train_symbol_counts':train_symbols,
      'position_token_exposure_counts':hit.tolist(),
      'position_gradient_step_counts':gradient_hit.tolist(),
      'positions_with_nonzero_gradient':int((gradient_hit>0).sum()),
      'by_test_total_length':by_length,
      'totals':{k:sum(row[k] for row in by_length.values()) for k in ['unrestricted_correct','restricted_correct','valid_output','n']},
      'trained_model_weights_saved':False}


def run(out:Path):
    assert not out.exists(),out
    torch.set_num_threads(2)
    runs=[]
    for seed in SEEDS:
        r=train_one(seed);runs.append(r)
        print('CONSTANT_NO_OFFSET',seed,r['totals'],'grad_positions',r['positions_with_nonzero_gradient'],flush=True)
    result={'version':'v0.40-constant-nooffset-matched-ablation-v1',
       'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'paired_reference':'benchmarks/v0.39_constant_offset_pilot.json',
       'same_train_rng_draws_as_offset':True,'training_total_lengths':list(TRAIN_TOTAL_RANGE),
       'test_total_lengths':list(TEST_TOTAL_RANGE),'alphabet':ALPHABET,
       'seeds':list(SEEDS),'steps':STEPS,'batch_size':BATCH_SIZE,'lr':LR,
       'model':'scratch MentraLM, identical init seed',
       'position_offset':None,'original_model_forward':True,
       'weights_saved':False,'runs':runs}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.output)
