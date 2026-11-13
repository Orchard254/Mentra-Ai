"""Saved E110 structured I/O inference, never alters the trained parent weights."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
import torch
from e110_input_output import (InputOutputRouter, load_frozen, fingerprint, sha_file,
                               command_tokens,use_router,MAX_LEN,HERE)


def load_router(seed=1301,results_dir=None):
    parents,parent_hashes,parent_files,known=load_frozen(seed)
    fn=Path(results_dir or HERE/'results')/f'seed_{seed}'/'frozen_input_output_router.pt'
    record=torch.load(fn,weights_only=True,map_location='cpu')
    if (record.get('scope')!='E110 conditional input/output router; E106 surrogate E108 POS E109 reverse'
            or record.get('seed')!=seed or record.get('parent_hashes')!=parent_hashes
            or record.get('parent_files')!=parent_files):
        raise ValueError('E110 checkpoint and frozen parent lineage do not match')
    router=InputOutputRouter();router.load_state_dict(record['state_dict'],strict=True)
    router.eval()
    for p in router.parameters():p.requires_grad_(False)
    if fingerprint(router)!=record['router_hash']:
        raise ValueError('E110 router weights corrupted or tampered')
    return parents,router,record


def predict(command,word,seed=1301,results_dir=None):
    command=command.upper().strip();word=word.lower().strip()
    if not word.isalpha() or not word.isascii() or not 1<=len(word)<=MAX_LEN:
        raise ValueError('Input must be 1-12 English a-z letters')
    command_tokens([command])
    parents,router,record=load_router(seed,results_dir)
    outputs,modes=use_router(router,parents[0],parents[3],[command],[word])
    with torch.no_grad():confidence=router(command_tokens([command])).softmax(-1)[0,modes[0]].item()
    return {'command':command,'input':word,'output':outputs[0],
            'selected_mode':['COPY','REVERSE'][modes[0]],'routing_confidence':round(confidence,5),
            'scope':'surrogate learned router; not open-ended NLP'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Mentra E110 frozen experiment I/O')
    p.add_argument('command',help='Example: COPY / REVERSE / READ BACKWARDS')
    p.add_argument('input_word',help='English word with 1-12 letters')
    p.add_argument('--seed',type=int,default=1301)
    p.add_argument('--results-dir',default=None)
    a=p.parse_args()
    print(predict(a.command,a.input_word,a.seed,a.results_dir))