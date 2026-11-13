"""Matched trainable-head controls for E109 (same pairs, batches, updates)."""
from __future__ import annotations
import json,random,torch
from torch import nn
from pathlib import Path
from types import SimpleNamespace
from e109_reverse_recovery import (load_parent,prepare_dataset,ReversalPointer,
                                    tokenize_words,loss_from_pairs,predict_words,exam)


def evaluate_control(seed,data_seed=81109,steps=325):
    torch.set_num_threads(1)
    (src,old,pos),_,_,_=load_parent(seed)
    data,_=prepare_dataset(data_seed)
    # Random/untaught baseline: same neural alignment head initialized from
    # scratch, same frozen E106 feature source, NO reversal updates.
    torch.manual_seed(seed+6109)
    fresh=ReversalPointer()
    fresh_result=exam(fresh,src,data['heldout_real'],show=0)

    # Frozen, randomly initialized character embeddings, in place of E106's
    # learned character embeddings; same model initialization / batches / LR.
    torch.manual_seed(seed+9001)
    random_embedding=nn.Embedding(27,16,padding_idx=0)
    random_embedding.eval()
    for p in random_embedding.parameters():p.requires_grad_(False)
    surrogate=SimpleNamespace(encoder=SimpleNamespace(chars=random_embedding))
    torch.manual_seed(seed+6109)
    model=ReversalPointer();optimizer=torch.optim.Adam(model.parameters(),lr=.008)
    X=tokenize_words([w[::-1] for w in data['train']]);Y=tokenize_words(data['train'])
    rnd=random.Random(seed+99)
    best_score=-1;best_weights=None
    for step in range(1,steps+1):
        picks=torch.tensor([rnd.randrange(len(data['train'])) for _ in range(96)])
        loss=loss_from_pairs(model,surrogate,X[picks],Y[picks])
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step%25==0 or step==steps:
            score=exam(model,surrogate,data['development'],show=0)['accuracy']
            if score>best_score:
                best_score=score;best_weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_weights,strict=True)
    random_results={name:{k:v for k,v in exam(model,surrogate,data[name],show=0).items() if k in ('correct','total','accuracy')}
                    for name in ('heldout_real','heldout_nonce')}
    return {'seed':seed,'data_seed':data_seed,'untrained_alignment_on_real':{k:fresh_result[k] for k in ('correct','total','accuracy')},
            'trained_with_random_frozen_char_embeddings':random_results,
            'deterministic_reverse_oracle':{'real_correct':len(data['heldout_real']),'nonce_correct':len(data['heldout_nonce'])},
            'interpretation':'If random frozen embeddings perform equally, E106 prior learning is not proven causally helpful.'}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='controls.json')
    a=parser.parse_args()
    runs=[evaluate_control(seed,81109+i) for i,seed in enumerate((1301,1302,1303))]
    Path(a.output).write_text(json.dumps({'runs':runs},indent=2)+'\n')
    for x in runs:print(json.dumps(x))