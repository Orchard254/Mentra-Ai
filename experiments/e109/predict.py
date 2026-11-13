"""Safe read-only inference for E109 reverse-spelling head + frozen E106 parent."""
import argparse,json,torch
from pathlib import Path
from e109_reverse_recovery import (HERE,load_parent,ReversalPointer,fingerprint,
                                  predict_words,sha_file)

def load(seed=1301,results=None):
    (source,recognizer,pos),expected,files,_=load_parent(seed)
    p=(Path(results) if results else HERE/'results')/f'seed_{seed}'/'frozen_reverse_head.pt'
    payload=torch.load(p,weights_only=True,map_location='cpu')
    if payload['scope']!='E109 reversal correction ONLY on E106 surrogate; no official Mentra promotion':
        raise ValueError('E109 checkpoint provenance mismatch')
    if payload['seed']!=seed or payload['parent_state_hashes']!=expected or payload['source_checkpoint_file_hashes']!=files:
        raise ValueError('Parent/model hash or seed mismatch')
    model=ReversalPointer();model.load_state_dict(payload['state_dict'],strict=True);model.eval()
    if fingerprint(model)!=payload['learned_head_hash']:raise ValueError('Reverse head hash mismatch')
    for p in model.parameters():p.requires_grad_(False)
    return model,source


def main():
    p=argparse.ArgumentParser();p.add_argument('words',nargs='+');p.add_argument('--seed',type=int,default=1301);p.add_argument('--results');args=p.parse_args()
    model,src=load(args.seed,args.results)
    outputs=predict_words(model,src,args.words)
    print(json.dumps([{'reversed_input':a,'recovered':b} for a,b in zip(args.words,outputs)],indent=2))

if __name__=='__main__':main()