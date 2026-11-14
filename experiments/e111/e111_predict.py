"""Inspect saved E111 closed-bank one-blank word completion (no training)."""
import argparse,json,sys
from pathlib import Path
import torch
from e111_missing_word import (HERE,WORDS,TRAIN,MissingWordHead,load_e110_parent,
  make_features,fingerprint,tokenize_sentence)
from e111_context_controls import FusionHead,fit_lexical_vectorizer,frozen_context

def predict_one(sentence,seed=1301,arm='lexical_plus_frozen_e106'):
    if sentence.count('[MASK]')!=1:raise ValueError('Exactly one [MASK] required')
    tokenize_sentence(sentence)
    parents,hashes,_,_=load_e110_parent(seed);source=parents[0]
    folder=HERE/'results'/f'seed_{seed}'
    if arm=='rnn':
        record=torch.load(folder/'frozen_missing_word_head.pt',map_location='cpu',weights_only=True)
        if record['parent_state_hashes']!=hashes or record['candidate_words']!=list(WORDS):
            raise ValueError('Incompatible parent or word vocabulary')
        head=MissingWordHead();head.load_state_dict(record['model_state_dict'],strict=True)
        if fingerprint(head)!=record['head_state_hash']:raise ValueError('Tampered head')
        from e111_missing_word import make_features
        x=make_features(source,[sentence])
        with torch.no_grad():logits=head(*x)
    else:
        if arm not in ('lexical_only','lexical_plus_frozen_e106'):raise ValueError('Unknown arm')
        record=torch.load(folder/f'{arm}.pt',map_location='cpu',weights_only=True)
        if record['parent_hashes']!=hashes:raise ValueError('Incompatible old model')
        vectorizer,_=fit_lexical_vectorizer()
        if record['vectorizer_vocabulary']!=vectorizer.vocabulary_:raise ValueError('Changed lexical feature ordering')
        if any(abs(a-b)>1e-8 for a,b in zip(record['vectorizer_idf'],vectorizer.idf_)):
            raise ValueError('Changed lexical feature weighting')
        head=FusionHead(len(vectorizer.vocabulary_),record['use_old']);head.load_state_dict(record['state_dict'],strict=True)
        if fingerprint(head)!=record['head_hash']:raise ValueError('Tampered head')
        x=torch.tensor(vectorizer.transform([sentence.replace('[MASK]','')]).toarray(),dtype=torch.float32)
        h=frozen_context(source,[(sentence,WORDS[0])])
        with torch.no_grad():logits=head(x,h)
    i=logits.argmax(-1).item()
    return WORDS[i]

if __name__=='__main__':
 p=argparse.ArgumentParser(description='E111 12-word closed-vocabulary fill-the-blank research model')
 p.add_argument('sentence',type=str);p.add_argument('--seed',type=int,default=1301)
 p.add_argument('--arm',choices=['rnn','lexical_only','lexical_plus_frozen_e106'],default='lexical_plus_frozen_e106')
 a=p.parse_args();print(json.dumps({'sentence':a.sentence,'prediction':predict_one(a.sentence,a.seed,a.arm),
  'seed':a.seed,'arm':a.arm,'scope':'research-only 12-word answer bank; not unrestricted text completion'}))