"""E124 research: learning reliability-aware trust from *verified past reports*.

Prior E119-E123 weights are read-only. The learner only observes source group
reports and earlier independently verified source history, never the current
truth, latent reliability or gold graph path at inference.

A PROVENANCE GROUP ID is provided by a synthetic metadata channel. Grouping
by that metadata is intentionally engineered, not independently discovered.
"""
from __future__ import annotations
import sys, json, copy, hashlib, math
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'mentra_e123'))
import e123_evidence_stop as E123
from e119_relational_transfer import fingerprint

SEEDS=(1301,1302,1303)
MAX_GROUPS=5
FEATURE_DIM=6

class TrustNet(nn.Module):
    """Permutation-invariant small neural evidence aggregator; no source IDs or answers encoded."""
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(FEATURE_DIM,32),nn.ReLU(),nn.Linear(32,24),nn.ReLU())
        self.finish=nn.Sequential(nn.Linear(24+2,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x,mask):
        # Every origin contributes one vector, regardless of copy count. The
        # copy count remains *observable* as a feature and may influence trust.
        per=self.encode(x)*mask[...,None]
        pooled=per.sum(1)
        summary=torch.stack((mask.sum(1),x[:,:,3].mul(mask).sum(1)),dim=-1)/5
        return self.finish(torch.cat((pooled,summary),dim=-1)).squeeze(-1)

@dataclass
class Batch:
    features:np.ndarray
    mask:np.ndarray
    target:np.ndarray
    examples:list[dict]

def sample_one(rng:np.random.Generator,kind='standard',groups=None, allow5=False, history_range=(10,40)):
    """Generate one new decision with unseen arbitrary origin labels.
    The history outcomes are previously observed independent checks, not
    current target outcomes. Copies of an origin share its current claim.
    """
    true=int(rng.integers(2))
    if kind in ('heavy_copy','positive_copy'): n=3
    else:n=int(groups if groups is not None else rng.integers(1,6 if allow5 else 5))
    rows=np.zeros((MAX_GROUPS,FEATURE_DIM),np.float32);mask=np.zeros(MAX_GROUPS,np.float32)
    reports=[];origins=[]
    for i in range(n):
        # Reliability distribution deliberately changes across independently
        # identified sources. Do not pass p to the neural model.
        if kind in ('heavy_copy','positive_copy'):
            p=float((rng.uniform(.30,.57) if kind=='heavy_copy' else rng.uniform(.58,.74)) if i==0 else rng.uniform(.72,.95))
            copies= int(rng.integers(5,10)) if i==0 else 1
        else:
            p=float(rng.uniform(.24,.49) if rng.random()<.18 else rng.uniform(.50,.96))
            copies=int(rng.choice([1,1,1,2,3,5,7]))
        m=int(rng.integers(history_range[0],history_range[1]+1))
        hits=int(rng.binomial(m,p)); history_rate=hits/m
        claim=true if rng.random()<p else 1-true
        # Current reports from one provenance source are copies; 0-6% of
        # reports may suffer transmission flips. Origin metadata stays shared.
        votes=[claim if rng.random()>.04 else 1-claim for _ in range(copies)]
        plus=sum(votes);frac=plus/copies;majority=int(frac>=.5)
        rows[i]=[float(2*majority-1), float((hits+1)/(m+2)), float(m/40),
                 float(np.log1p(copies)/np.log(11)),float(frac),float(max(frac,1-frac))]
        mask[i]=1
        source_id=f'src-{int(rng.integers(10**9,10**10))}'
        origins.append(dict(source_id=source_id,p=p,history_hits=hits,history_n=m,vote=majority,copies=copies,claims=votes))
        for v in votes:reports.append(dict(source_id=source_id,claim=v))
    return rows,mask,true,dict(truth=true,reports=reports,origins=origins,kind=kind)

def make_batch(seed,n,kind='standard',allow5=False,history_range=(10,40)):
    rng=np.random.default_rng(seed)
    rows=[];mask=[];target=[];ex=[]
    for i in range(n):
        a,b,c,d=sample_one(rng,kind=kind,allow5=allow5,history_range=history_range)
        rows.append(a);mask.append(b);target.append(c);ex.append(d)
    return Batch(np.stack(rows),np.stack(mask),np.asarray(target,np.float32),ex)

def tensors(batch):
    return (torch.from_numpy(batch.features),torch.from_numpy(batch.mask),torch.from_numpy(batch.target))

def empirical_p(batch):
    """Beta(1,1) reliability estimate; each independent origin counted once.
    Approximation: treat each group's majority as a single report, ignoring
    within-origin transmission noise. All inputs are observable histories.
    """
    x=batch.features;m=batch.mask
    p=np.clip(x[:,:,1],1e-4,1-1e-4)
    logit=(np.log(p/(1-p))*x[:,:,0]*m).sum(axis=1)
    return 1/(1+np.exp(-np.clip(logit,-50,50)))

def true_p_oracle(batch):
    """Diagnostic upper-control: leaks latent reliabilities, never used in training/inference."""
    ls=[]
    for ex in batch.examples:
        logit=0
        for v in ex['origins']:
            p=float(np.clip(v['p'],.001,.999))
            logit+=(2*v['vote']-1)*math.log(p/(1-p))
        ls.append(1/(1+math.exp(-max(min(logit,50),-50))))
    return np.array(ls)

def raw_vote_p(batch):
    return np.array([1/(1+math.exp(-np.clip(sum(2*r['claim']-1 for r in ex['reports'])*.9,-40,40))) for ex in batch.examples])

def dedup_majority_p(batch):
    return np.array([1/(1+math.exp(-np.clip(sum(2*g['vote']-1 for g in ex['origins'])*1.1,-40,40))) for ex in batch.examples])

def metrics(p,y,threshold=.8):
    p=np.asarray(p);y=np.asarray(y)
    answered=(p>=threshold)|(p<=1-threshold)
    choice=(p>=.5).astype(int)
    correct=(choice==y)
    n=int(len(y));a=int(answered.sum()); c=int((answered&correct).sum());h=a-c
    # +1 correct, -3 wrong and +.1 cautious abstention: fixed asymmetry.
    utility=(c-3*h+.1*(n-a))/n
    ece=0
    for lo in np.linspace(0,1,11)[:-1]:
        mask=(p>=lo)&(p<lo+.100001)
        if mask.any():ece+=float(mask.mean())*abs(float(y[mask].mean()-p[mask].mean()))
    return dict(n=n,answered=a,correct=c,wrong=h,abstained=n-a,
                selective_accuracy=round(c/max(a,1),5),coverage=round(a/n,5),
                utility=round(utility,5),brier=round(float(np.mean((p-y)**2)),6),
                ece=round(float(ece),5),threshold=threshold)

def choose_threshold(p,y):
    values=[.55,.60,.65,.70,.75,.80,.85,.90,.95,.975]
    result=[(metrics(p,y,t)['utility'],t) for t in values]
    return max(result,key=lambda v:(v[0],v[1]))[1]

@torch.no_grad()
def scores(net,batch):
    x,m,_=tensors(batch)
    return net(x,m).sigmoid().cpu().numpy()

def fit_one(seed,steps=500,train_n=12500,dev_n=2500):
    torch.set_num_threads(1)
    train=make_batch(seed*131+71,train_n)
    dev=make_batch(seed*137+79,dev_n)
    # Inject heavy duplicate examples in training rather than only on test.
    trap=make_batch(seed*139+83,train_n//4,kind='heavy_copy')
    X=torch.from_numpy(np.concatenate((train.features,trap.features)))
    M=torch.from_numpy(np.concatenate((train.mask,trap.mask)))
    Y=torch.from_numpy(np.concatenate((train.target,trap.target)))
    DX,DM,DY=tensors(dev)
    torch.manual_seed(seed+124000);net=TrustNet();before=fingerprint(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=1e-4)
    rng=np.random.default_rng(seed*919);curve=[];best_brier=float('inf');best=None;beststep=0
    for step in range(1,steps+1):
        inds=torch.from_numpy(rng.integers(0,len(Y),size=384))
        net.train();logits=net(X[inds],M[inds]);loss=F.binary_cross_entropy_with_logits(logits,Y[inds])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%50==0:
            net.eval()
            with torch.no_grad():
                pred=net(DX,DM).sigmoid();brier=float(((pred-DY)**2).mean())
            curve.append(dict(step=step,loss=round(float(loss),5),dev_brier=round(brier,6)))
            if brier<best_brier:best_brier=brier;best=copy.deepcopy(net.state_dict());beststep=step
    net.load_state_dict(best);net.eval().requires_grad_(False)
    assert fingerprint(net)!=before
    dprobs=scores(net,dev)
    threshold=choose_threshold(dprobs,dev.target)
    ck=dict(seed=seed,state_dict=net.state_dict(),fingerprint=fingerprint(net),beststep=beststep,
            threshold=threshold,train_n=train_n,trap_n=len(trap.target),dev_n=dev_n)
    torch.save(ck,HERE/'results'/f'seed_{seed}_trust.pt')
    return net,ck,dict(seed=seed,params=sum(p.numel() for p in net.parameters()),beststep=beststep,
                       threshold=threshold,dev=metrics(dprobs,dev.target,threshold),
                       curve=curve,fingerprint=ck['fingerprint'])

def load(seed):
    x=torch.load(HERE/'results'/f'seed_{seed}_trust.pt',map_location='cpu',weights_only=True)
    net=TrustNet();net.load_state_dict(x['state_dict']);net.eval().requires_grad_(False)
    assert fingerprint(net)==x['fingerprint']
    return net,x

def evaluate(net,threshold,seed,n=3200,kind='standard',allow5=False,history_range=(10,40)):
    b=make_batch(seed,n,kind,allow5,history_range)
    preds={
     'E124_learned':scores(net,b),
     'independent_vote_naive':raw_vote_p(b),
     'dedup_majority':dedup_majority_p(b),
     'dedup_reliability_beta':empirical_p(b),
     'oracle_latent_p_not_available_to_model':true_p_oracle(b)}
    return {name:metrics(p,b.target,threshold) for name,p in preds.items()},b,preds

def history_reversal_probe(net,threshold,seed,n=400):
    """Same claims, same origins, replace *past verified performance only*.
    Counterfactual history is observable to the learner; truth stays private.
    """
    b=make_batch(seed,n,'heavy_copy');before=scores(net,b)
    x=b.features.copy()
    # Change old performance evidence for origin 0 from its observed rate to
    # a new span showing it was very accurate. All current votes unchanged.
    x[:,0,1]=.95
    changed=Batch(x,b.mask,b.target,b.examples)
    after=scores(net,changed)
    return dict(n=n,mean_probability_before=float(before.mean()),mean_probability_after=float(after.mean()),
      mean_abs_change=float(np.abs(after-before).mean()),changed_gt_010=int((np.abs(after-before)>.10).sum()),
      example=[dict(current_truth=int(b.target[i]),origin0_vote=b.examples[i]['origins'][0]['vote'],
      before=round(float(before[i]),4),after=round(float(after[i]),4)) for i in range(8)])

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=1301);parser.add_argument('--steps',type=int,default=500)
    args=parser.parse_args();net,ck,report=fit_one(args.seed,args.steps);print(json.dumps(report,indent=2))