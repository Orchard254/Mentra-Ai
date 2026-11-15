"""Generate deterministic tiny letters -> words -> sentences fixtures; no project weights are used."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def generate(root, steps=35):
    root=Path(root).resolve();rng=random.Random(1729)
    words=['cat', 'dog', 'bird', 'fish', 'child', 'tree', 'book', 'cup', 'red', 'blue', 'green', 'small', 'warm', 'quiet', 'runs', 'reads', 'rests', 'sings']
    documents={
        'letters':['Letters: '+' '.join(rng.sample('abcdefghijklmnopqrstuvwxyz',12))+'.' for _ in range(96)],
        'words':['Words: '+' '.join(rng.sample(words,8))+'.' for _ in range(96)],
        'sentences':[f"The {rng.choice(['cat','dog','bird','child'])} {rng.choice(['rests','runs','reads','sings'])} beside the {rng.choice(['tree','book','cup'])}. "
                     +f"A {rng.choice(['red','blue','green','small','warm','quiet'])} {rng.choice(['fish','bird','cat','dog'])} waits near {i} stones." for i in range(96)],
    }
    stages=[]
    for name,texts in documents.items():
        folder=root/'data'/'demo'/name;folder.mkdir(parents=True,exist_ok=True)
        contents=''.join(json.dumps({'text':text})+'\n' for text in texts)
        path=folder/'documents.jsonl'
        if path.exists() and path.read_text()!=contents:raise ValueError(f'refusing to replace changed demo data: {path}')
        path.write_text(contents,encoding='utf-8')
        stages.append({'name':name,'data_paths':[f'data/demo/{name}'],'steps':steps,
                       'replay_fraction':.15 if stages else 0,'replay_from':[s['name'] for s in stages],
                       'gate':{'max_heldout_loss':20,'max_retention_regression':10},
                       'optimizer_reset':False,'learning_rate_scale':1.})
    config={'version':1,'experiment':True,
            'model':{'n_layers':1,'d_model':64,'n_heads':4,'intermediate':128,'context_size':64,'vocab_size':320},
            'training':{'learning_rate':.001,'batch_size':2,'gradient_accumulation':1,
                        'sequence_length':32,'seed':42,'device':'auto','precision':'fp32'},
            'tokenizer':{'vocab_size':320},'heldout_fraction':.1,'split_seed':42,
            'checkpoint_every':10,'generation_tokens':12,'sample_prompts':['Letters: a b','Words: cat','The cat'],
            'stages':stages}
    path=root/'curriculum.demo.json';contents=json.dumps(config,indent=2)+'\n'
    if path.exists() and path.read_text()!=contents:raise ValueError('refusing to replace changed demo curriculum; use another --root')
    path.write_text(contents,encoding='utf-8')
    print(f'Created {path}; 3 stages, 96 documents each, {steps} updates per stage.')
    print('Demo checks are permissive plumbing checks, not evidence of mastery.')
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--steps',type=int,default=35)
    args=parser.parse_args()
    if args.steps<1:parser.error('--steps must be positive')
    generate(args.root,args.steps)


if __name__=='__main__':main()
