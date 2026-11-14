"""E116: true greedy E109 failure recognition + optional frozen E112 correction.

Do not use E109 gold target at inference. The teacher uses it only for training
labels. Parent lineage E106->E112 is a research surrogate, not Academy student.
Splits of genuine dictionary words are made by SHA256(prefix-4) before modeling.
This experiment studies error detection separately from cross-skill correction.
"""
from __future__ import annotations
import sys, json, hashlib, random, time, math, argparse
from pathlib import Path
import numpy as np
import cmudict
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'mentra_e114'))
sys.path.insert(0,str(ROOT/'mentra_e115'))
from e114_help_router import torch,nn,F,load_parents,load_memory,fingerprint,old_snapshot,assert_equal_snapshots,add_memory_proposals,baseline_outputs
from e109_reverse_recovery import tokenize_words,decode_ids
from e113_cross_skill_repair import all_prior_word_forms

SEEDS=(1301,1302,1303)
ROOT_OUT=Path(__file__).parent
SPLIT_SEED='MENTRA_E116_PREDEFINED_PREFIX4_SPLIT_v1'

def split_word(w):
    key=f'{SPLIT_SEED}|{w[:4]}'
    bucket=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%100
    return 'train' if bucket<60 else ('dev' if bucket<80 else 'test')

def feature_from_prob(p,output):
    """No correct spelling or reversed input used to construct feature vector."""
    n=len(output);v=p[:n].detach().cpu().float()
    top2=v.topk(2,dim=1).values
    c=top2[:,0].numpy();margin=(top2[:,0]-top2[:,1]).numpy()
    entropy=(-(v.clamp_min(1e-10)*v.clamp_min(1e-10).log()).sum(1)/math.log(27)).numpy()
    def pad(x,value):return list(map(float,x))+[value]*(12-len(x))
    arr=[n/12.,*pad(c,1.),*pad(margin,1.),*pad(entropy,0.)]
    arr += [float(np.min(c)),float(np.mean(c)),float(np.std(c)),float(np.min(margin)),float(np.mean(margin)),
            float(np.mean(entropy)),float(sum(c<.75)/n),float(sum(c<.9)/n),float(sum(c<.98)/n)]
    # Output-only orthographic features, no correct letters leaked
    arr += [float(output[0]==output[1]),float(output[1]==output[2]) if n>2 else 0.,
            float(sum(a==b for a,b in zip(output,output[1:]))/n),
            float(sum(x in 'aeiou' for x in output)/n)]
    return np.asarray(arr,dtype=np.float32)

DIM=1+12*3+9+4

class NaturalErrorGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(DIM,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x):return self.net(x).flatten()


def collect(seed,words,source,reverse):
    out=[]
    for start in range(0,len(words),512):
        chunk=words[start:start+512]
        x=tokenize_words([w[::-1] for w in chunk])
        with torch.no_grad():p,_,_=reverse(x,source.encoder.chars)
        for i,w in enumerate(chunk):
            pred=decode_ids(p[i,:len(w)].argmax(-1))
            out.append({'word':w,'seed':seed,'pred':pred,'error':int(pred!=w),
                        'split':split_word(w),'feat':feature_from_prob(p[i],pred)})
    return out


def get_dictionary():
    # Drop all earlier exposed lexical forms from detector study; strict safety
    # exception of 2 named historic bank errors which are dedicated untouched probes.
    excluded=all_prior_word_forms() | {'exasperation','expensively'}
    snapshot=ROOT_OUT/'dictionary_words.txt'
    if snapshot.exists():
        data=snapshot.read_text().splitlines()
        assert data==sorted(set(data)) and all(4<=len(w)<=12 and w.isascii() and w.isalpha() for w in data)
    else:
        data=sorted({w.lower() for w in cmudict.words() if w.isascii() and w.isalpha()
                    and 4<=len(w)<=12 and w.lower() not in excluded})
    assert not (set(data)&excluded)
    return data,excluded


def signature(mods):return {name:fingerprint(m) for name,m in mods.items()}


def dataset(seed_list=SEEDS,limit=None):
    torch.set_num_threads(1)
    vocab,_=get_dictionary()
    if limit:vocab=vocab[:limit]
    results=[];parent_sigs={};parent_snapshots={};parents_by_seed={}
    for seed in seed_list:
        a,_,_,known=load_parents(seed)
        b,mem,bank=load_memory(seed)
        assert fingerprint(a[0])==fingerprint(b)
        mods=dict(zip(('source','recognizer','pos','reverse','router','cloze'),a))|{'memory':mem}
        assert all(not p.requires_grad for m in mods.values() for p in m.parameters())
        parent_sigs[str(seed)]=signature(mods)
        parent_snapshots[seed]=(old_snapshot(a,known),known)
        parents_by_seed[seed]=(a,mem,bank)
        t=time.perf_counter();z=collect(seed,vocab,a[0],a[3]);results+=z
        print('collected',seed,'words',len(z),'true errors',sum(r['error'] for r in z),'elapsed',round(time.perf_counter()-t,2),flush=True)
    return results,parents_by_seed,parent_sigs,parent_snapshots


def pack(records):
    return torch.from_numpy(np.stack([r['feat'] for r in records])),torch.tensor([r['error'] for r in records],dtype=torch.float32)


def train_network(train,seed,steps=250):
    """Train on ALL positive true greedy errors and fixed subsample of corrects.

    Negative subsampling is not an evaluation distribution. DEV/TEST retain true
    natural prevalence. Learner receives no word spellings or gold at inference.
    """
    rng=random.Random(116120+seed)
    positives=[r for r in train if r['error']]
    negatives=[r for r in train if not r['error']]
    chosen=positives+rng.sample(negatives,min(len(negatives),len(positives)*35))
    rng.shuffle(chosen)
    X,Y=pack(chosen)
    torch.manual_seed(seed+11600);m=NaturalErrorGate();opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.002)
    # Weighted loss balances true error examples; not tuned on TEST.
    weight=torch.where(Y>0,torch.tensor(5.),torch.tensor(1.))
    for i in range(steps):
        z=m(X);loss=(F.binary_cross_entropy_with_logits(z,Y,reduction='none')*weight).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    m.eval().requires_grad_(False)
    return m,{'positives':len(positives),'sampled_negatives':len(chosen)-len(positives),'steps':steps,'loss':float(loss.item())}


def neural_probs(m,records):
    out=[]
    with torch.no_grad():
        for i in range(0,len(records),2048):
            X,_=pack(records[i:i+2048]);out.extend(m(X).sigmoid().numpy().tolist())
    return np.asarray(out)


def min_conf_score(records):
    return np.asarray([1-float(np.min(r['feat'][1:1+len(r['word'])])) for r in records])


def metrics_at(p,rows,thr):
    y=np.asarray([r['error'] for r in rows]);p=np.asarray(p);flag=p>=thr
    tp=int(np.sum(flag&(y==1)));fp=int(np.sum(flag&(y==0)));fn=int(np.sum(~flag&(y==1)));tn=int(np.sum(~flag&(y==0)))
    return {'positive':int(sum(y)),'count':len(y),'TP':tp,'FP':fp,'FN':fn,'TN':tn,
      'recall':round(tp/max(tp+fn,1),5),'precision':round(tp/max(tp+fp,1),5),
      'false_alarm_rate':round(fp/max(fp+tn,1),6),'alarms':int(sum(flag))}


def tune_threshold(p,rows,max_fpr=.001):
    """Pick the highest-recall operating point under a DEV-only false-alarm budget.

    Threshold at the (budget+1)-th highest negative score, with nextafter to
    exclude ties. No examination labels or test prevalence consulted.
    """
    p=np.asarray(p,dtype=np.float64)
    negatives=np.sort(p[np.asarray([r['error']==0 for r in rows])])
    allowance=int(max_fpr*len(negatives))
    if allowance>=len(negatives):threshold=0.0
    else:threshold=float(np.nextafter(negatives[-(allowance+1)],np.inf))
    result=metrics_at(p,rows,threshold)
    assert result['FP']<=allowance
    return threshold,result



if __name__=='__main__':
    raise SystemExit('Run collect_seed.py 1301/1302/1303, then e116_run_cached.py. See README.md.')