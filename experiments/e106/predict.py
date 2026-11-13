"""Use E106 frozen SURROGATE checkpoints for word recognition, no training."""
import argparse
from pathlib import Path
import torch
from experiment import LexicalStage, RecognitionHead, fingerprint, tensors

def load(root,seed):
    folder=Path(root)/f'seed_{seed}'
    source=torch.load(folder/'frozen_source.pt',map_location='cpu',weights_only=True)
    head_data=torch.load(folder/'frozen_head.pt',map_location='cpu',weights_only=True)
    if source['scope']!='surrogate NOT E105' or head_data['scope']!='surrogate NOT E105':
        raise RuntimeError('Unsupported checkpoint provenance')
    if source['seed']!=seed or head_data['seed']!=seed:raise RuntimeError('Seed mismatch')
    lex=LexicalStage(len(source['vocab']))
    lex.load_state_dict(source['state_dict'],strict=True)
    head=RecognitionHead(len(source['vocab']))
    head.load_state_dict(head_data['state_dict'],strict=True)
    digest=fingerprint(lex)
    if digest!=source['frozen_source_sha256'] or digest!=head_data['source_sha256']:
        raise RuntimeError('Frozen source fingerprint mismatch')
    lex.eval();head.eval()
    for p in [*lex.parameters(),*head.parameters()]:p.requires_grad_(False)
    return lex,head,source['vocab']

def predict(root,seed,words):
    lex,head,vocab=load(root,seed)
    with torch.no_grad(): probs=head(lex.encoder(tensors(words))).softmax(1)
    out=[]
    for w,scores in zip(words,probs):
        value,ix=scores.max(0);id=ix.item()
        out.append({'input':w,'recognized':vocab[id] if id<len(vocab) else '<UNKNOWN>',
                    'model_confidence':round(value.item(),4)})
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('words',nargs='+')
    p.add_argument('--seed',type=int,default=1301)
    p.add_argument('--checkpoints',default='results')
    a=p.parse_args()
    for x in predict(a.checkpoints,a.seed,a.words):print(x)
if __name__=='__main__':main()