"""Predict ambiguous masked word using E118 frozen contextual head.

Usage: python e118_predict.py 'The rainy _eason begins soon.' --seed 1302
The stored checkpoint never receives the answer as input.
"""
from __future__ import annotations
import argparse,json,hashlib
import torch
from e118_contextual_cloze import (HERE,SEEDS,MASKS,ANSWER_WORDS,INDEX,load_full_lineage,
  ContextReranker,fit_vectorizer,make_rows,make_features,pattern_prior,dataset_hash,fingerprint)

def answer(sentence,seed=1302,arm='context_plus_memory'):
    if seed not in SEEDS:raise ValueError('Unknown saved parent seed')
    possible=[mask for mask in MASKS if mask in sentence]
    if len(possible)!=1 or sentence.count(possible[0])!=1:
        raise ValueError('Provide a sentence with exactly one E118 ambiguous spelling pattern: '+', '.join(MASKS))
    mask=possible[0]
    rows=[{'context':sentence,'pattern':mask,'answer':MASKS[mask][0]}]
    _,mods,bank,_=load_full_lineage(seed)
    data=torch.load(HERE/'results'/f'seed_{seed}'/f'{arm}.pt',map_location='cpu',weights_only=True)
    if data['seed']!=seed or data['train_data_hash']!=dataset_hash() or tuple(data['answer_words'])!=ANSWER_WORDS:
        raise ValueError('Incompatible saved E118 checkpoint')
    vec=fit_vectorizer(make_rows('train'))
    sha=hashlib.sha256(json.dumps({k:int(v) for k,v in vec.vocabulary_.items()},sort_keys=True).encode()).hexdigest()
    if sha!=data['vectorizer_vocabulary_sha']:raise ValueError('Vectorizer fingerprint mismatch')
    model=ContextReranker(len(vec.vocabulary_),arm=='context_plus_memory')
    model.load_state_dict(data['state_dict'],strict=True);model.eval().requires_grad_(False)
    if fingerprint(model)!=data['model_fingerprint']:raise ValueError('Checkpoint tampering')
    x,allowed,_=make_features(vec,rows)
    prior=pattern_prior(mods['source'],mods['memory'],bank,[mask])
    with torch.no_grad():
        a=model(x,allowed,prior if arm=='context_plus_memory' else None)[0]
        all_scores=torch.softmax(a,dim=-1)
    top=sorted([{'word':w,'probability':round(float(all_scores[INDEX[w]]),4)}
                for w in MASKS[mask]],key=lambda r:-r['probability'])
    parent=ANSWER_WORDS[int(prior[0].argmax())]
    return {'pattern':mask,'context':sentence,'model_prediction':top[0]['word'],
            'frozen_e112_no_context':parent,'candidate_scores':top,'arm':arm,
            'note':'Fixed familiar E112 word bank, not unrestricted unknown word spelling'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('sentence');p.add_argument('--seed',type=int,default=1302,choices=SEEDS)
    p.add_argument('--arm',default='context_plus_memory',choices=['context_only','context_plus_memory'])
    a=p.parse_args();print(json.dumps(answer(a.sentence,a.seed,a.arm),indent=2))