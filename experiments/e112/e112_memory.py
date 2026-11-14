"""E112 separate small closed-vocabulary trainable memory path for familiar words.

Only input pattern and stored word IDs supervise the new head; no parent
parameters updated. A result for this familiar-word arm does NOT apply to
unfamiliar vocabulary. Blind/test masks are kept out of its training pool.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, random, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from e112_missing_letters import (HERE,ROOT,ALPHABET,MAX_LEN,MASK,HARD,FAMILIAR,
    tokenize_masked,mask_word,make_data,reserved_patterns,load_parents,fingerprint,
    model_cost,old_snapshot,assert_equal_snapshots,file_hash)

class FamiliarMemoryHead(nn.Module):
    def __init__(self,vocab_size,hidden=48):
        super().__init__()
        self.mask_symbol=nn.Parameter(torch.randn(16)*.02)
        self.pos=nn.Embedding(MAX_LEN,16)
        self.gru=nn.GRU(16,hidden,bidirectional=True,batch_first=True)
        self.cls=nn.Sequential(nn.LayerNorm(hidden*2),nn.Linear(hidden*2,vocab_size))
    def forward(self,x,frozen_chars):
        with torch.no_grad():embedded=frozen_chars(x.clamp(max=26))
        embedded=torch.where((x==MASK).unsqueeze(-1),self.mask_symbol.view(1,1,16),embedded)
        z=embedded+self.pos(torch.arange(MAX_LEN)).unsqueeze(0)
        _,h=self.gru(z)
        return self.cls(torch.cat([h[-2],h[-1]],-1))

def unambiguous_matching(word,bank):
    matches=[w for w in bank if len(w)==len(word) and all(a=='_' or a==b for a,b in zip(word,w))]
    return matches[0] if len(matches)==1 else '<AMBIGUOUS_OR_UNKNOWN>'

def predict(model,source,masked,bank):
    xs=tokenize_masked(masked)
    with torch.no_grad():probs=model(xs,source.encoder.chars).softmax(-1)
    idx=probs.argmax(-1).tolist()
    predicted=[bank[i] for i in idx]
    return predicted,[round(float(probs[i,j]),4) for i,j in enumerate(idx)]

def evaluate(model,source,patterns,bank,words):
    counts={};wrong=[];examples=[];baseline={}
    for n in (1,2,3):
        masked=[patterns[w][n] for w in words]
        predictions,confidence=predict(model,source,masked,bank)
        base=[unambiguous_matching(m,bank) for m in masked]
        counts[str(n)]={'correct':sum(a==b for a,b in zip(predictions,words)),'total':len(words)}
        baseline[str(n)]={'correct':sum(a==b for a,b in zip(base,words)),'total':len(words)}
        for m,y,p,c,heur in zip(masked,words,predictions,confidence,base):
            obj={'masked':m,'expected':y,'predicted':p,'confidence':c,'dictionary_unique_match':heur,'correct':p==y}
            if len(examples)<15:examples.append(obj)
            if p!=y and len(wrong)<50:wrong.append(obj)
    count=sum(v['correct'] for v in counts.values());total=3*len(words)
    hcount=sum(v['correct'] for v in baseline.values())
    return {'correct':count,'total':total,'accuracy':round(count/total,6),'per_missing':counts,
            'train_word_bank_unique_match':{'correct':hcount,'total':total,'accuracy':round(hcount/total,6),'per_missing':baseline},
            'examples':examples,'failures':wrong}

def other_dev_patterns(data,final_patterns,seed):
    rng=random.Random(seed+99187);out={}
    for w in data['familiar']:
        out[w]={}
        for n in (1,2,3):
            for attempt in range(100):
                m=mask_word(w,n,rng,contiguous=(rng.random()<.7))
                if m!=final_patterns[w][n]:break
            out[w][n]=m
    return out

def run(seed=1301,data_seed=112031,steps=500,output_root=None):
    torch.set_num_threads(1);t0=time.perf_counter()
    parents,hashes,files,known=load_parents(seed);source=parents[0]
    old=old_snapshot(parents,known)
    data,meta=make_data(data_seed);bank=data['familiar'];target={w:i for i,w in enumerate(bank)}
    final=reserved_patterns(data,data_seed)
    dev=other_dev_patterns(data,final,data_seed)
    all_test_dev={m for d in list(final.values())+list(dev.values()) for m in d.values()}
    rng=random.Random(seed+8112);pairs=[]
    for word in bank:
        repeats=100 if word in HARD else 40
        for _ in range(repeats):
            for attempt in range(200):
                n=rng.randint(1,3);mask=mask_word(word,n,rng,contiguous=rng.random()<.7)
                if mask not in all_test_dev:break
            else:continue
            pairs.append((mask,word))
    assert not set(s for s,_ in pairs)&all_test_dev
    tx=tokenize_masked([x for x,y in pairs]);ty=torch.tensor([target[y] for x,y in pairs])
    torch.manual_seed(seed+17000);net=FamiliarMemoryHead(len(bank));before=fingerprint(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.007,weight_decay=.0001)
    best=-1;best_step=0;weights=None
    for step in range(1,steps+1):
        idx=torch.randint(len(pairs),(160,))
        logits=net(tx[idx],source.encoder.chars)
        loss=F.cross_entropy(logits,ty[idx]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%25==0:
            net.eval();quality=evaluate(net,source,dev,bank,bank)['correct']
            if quality>best:
                best=quality;best_step=step;weights=copy.deepcopy(net.state_dict())
            net.train()
    assert before!=fingerprint(net)
    net.load_state_dict(weights,strict=True);net.eval().requires_grad_(False)
    overall=evaluate(net,source,final,bank,bank)
    difficult=evaluate(net,source,final,bank,data['hard'])
    dev_result=evaluate(net,source,dev,bank,bank)
    after=old_snapshot(parents,known);assert_equal_snapshots(old,after)
    assert hashes=={k:fingerprint(m) for k,m in zip(('source','recognizer','pos','reverse','router','cloze'),parents)}
    assert all(not p.requires_grad for m in parents for p in m.parameters())
    dest=Path(output_root or HERE/'results')/f'seed_{seed}';dest.mkdir(exist_ok=True,parents=True)
    cp={'scope':'E112 familiar masked word identity; E111 frozen surrogate, NOT Academy',
        'seed':seed,'data_seed':data_seed,'parent_hashes':hashes,'parent_files':files,
        'bank':bank,'model_hash':fingerprint(net),'state_dict':net.state_dict()}
    torch.save(cp,dest/'familiar_memory_head.pt')
    reread=torch.load(dest/'familiar_memory_head.pt',weights_only=True)
    check=FamiliarMemoryHead(len(bank));check.load_state_dict(reread['state_dict'],strict=True)
    assert fingerprint(check)==reread['model_hash']
    report={'experiment':'E112_familiar_neural_memory','seed':seed,'data_seed':data_seed,
            'frozen_params':sum(model_cost(m) for m in parents),'trained_params':model_cost(net),
            'model_hash':fingerprint(net),'trained_examples':len(pairs),'updates':steps,
            'selected_step':best_step,'development':dev_result,
            'familiar_reserved':overall,'hardword_reserved':difficult,
            'old_weights_unchanged':True,'old_outputs_unchanged':True,
            'training_seconds':round(time.perf_counter()-t0,3),
            'limitations':['Closed-bank familiar word ID selection, NOT unseen word restoration',
                           'Trained per word type; reserved corrupted spellings excluded',
                           'Some masks have more than one correct lexicon match']}
    (dest/'memory_report.json').write_text(json.dumps(report,indent=2))
    return report

def load_memory(seed=1301,root=None):
    parents,hashes,_,_=load_parents(seed)
    obj=torch.load(Path(root or HERE/'results')/f'seed_{seed}'/'familiar_memory_head.pt',weights_only=True)
    if obj['seed']!=seed or obj['parent_hashes']!=hashes:raise ValueError('Parents do not match')
    net=FamiliarMemoryHead(len(obj['bank']));net.load_state_dict(obj['state_dict'],strict=True)
    if fingerprint(net)!=obj['model_hash']:raise ValueError('Tampered memory head')
    return parents[0],net.eval().requires_grad_(False),obj['bank']

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=1301)
    parser.add_argument('--data-seed',type=int,default=112031);parser.add_argument('--steps',type=int,default=500)
    args=parser.parse_args();out=run(args.seed,args.data_seed,args.steps)
    print(json.dumps({k:out[k]['correct'] for k in ('development','familiar_reserved','hardword_reserved')},indent=2));print('time',out['training_seconds'])