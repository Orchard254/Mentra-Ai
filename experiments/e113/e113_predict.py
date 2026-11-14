"""E113 read-only composed inference: E110 router -> E109 reverse -> E112 memory.

Examples:
  python e113_predict.py REVERSE noitarepsaxe --seed 1302
  python e113_predict.py COPY noitarepsaxe --seed 1302
No checkpoint is modified. This is a research demo, not a language model.
"""
import argparse,json
import torch
from e113_confirmation import repair_reversed_inputs
from e112_missing_letters import load_parents
from e112_memory import load_memory
from e110_input_output import use_router

def route_and_repair(command,word,seed=1302):
    if command not in ('COPY','REVERSE'):raise ValueError('Only trained COPY and REVERSE commands supported')
    if not 4<=len(word)<=12 or not word.isascii() or not word.isalpha() or not word.islower():
        raise ValueError('Lowercase alphabetic input of 4–12 characters required')
    torch.set_num_threads(1)
    parents,hashes,_,_=load_parents(seed)
    source,_,_,reverse,router,_=parents
    src2,memory,bank=load_memory(seed)
    assert hashes['source'] == __import__('e112_missing_letters').fingerprint(src2)
    raw,ops=use_router(router,source,reverse,[command],[word])
    result=raw[0]
    repair=None
    if ops[0]==1:
        old,fixed,changes,_=repair_reversed_inputs([word],source,reverse,memory,bank)
        if old[0]!=raw[0]:raise AssertionError('Router and reverse head disagreement')
        result=fixed[0]
        repair=changes[0] if changes else None
    return {'seed':seed,'command':command,'input':word,'old_output':raw[0],
            'output':result,'frozen_memory_repair_used':repair is not None,
            'repair':repair, 'all_previous_weights_frozen':True}

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('command',choices=('COPY','REVERSE'))
    ap.add_argument('input_word')
    ap.add_argument('--seed',type=int,choices=(1301,1302,1303),default=1302)
    opts=ap.parse_args()
    print(json.dumps(route_and_repair(opts.command,opts.input_word,opts.seed),indent=2))