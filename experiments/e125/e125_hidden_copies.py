"""E125: learn common-origin groups from temporally matched VERIFIED historic reports.

Frozen E124 TrustNet consumes groups inferred independently from report histories.
Gold origin IDs are only labels for the separate supervised relation detector and
for heldout audit; never model inference features.
Research only, E106 surrogate lineage, NOT autonomous continual-learning.
"""
from __future__ import annotations
import copy, hashlib, json, math, sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'mentra_e124'))
import e124_trust as T
from e119_relational_transfer import fingerprint

SEEDS=(1301,1302,1303)
FEATURES=12

@dataclass
class Network:
    historical:np.ndarray # N,H observable past reports
    verified:np.ndarray # H previously verified truth, not current target
    current:np.ndarray # N current reports
    gold:int # NOT available to E125 inference
    roots:np.ndarray # hidden provenance, training label and evaluation ONLY
    source_p:np.ndarray # latent, never a model input
    parents:np.ndarray # hidden copying network

def generate(rng,n=5,H=48,copy_prob=.45,copy_fidelity=(.90,.985),confound=.06,short=False):
    """Temporal network with shared errors due both to copying and truth/common shock."""
    H=int(H)
    y=rng.integers(0,2,size=H+1,dtype=np.int8)
    common=rng.random(H+1)<confound
    hist=np.zeros((n,H+1),np.int8)
    roots=np.arange(n,dtype=np.int32)
    parents=np.full(n,-1,np.int32)
    ps=np.empty(n,np.float32)
    for j in range(n):
        if j>0 and rng.random()<copy_prob:
            pidx=int(rng.integers(j));parents[j]=pidx;roots[j]=roots[pidx]
            ps[j]=ps[pidx] # hidden origin reliability, not used by learned model
            fidelity=rng.uniform(*copy_fidelity)
            hist[j]=np.where(rng.random(H+1)<fidelity,hist[pidx],1-hist[pidx])
        else:
            prob=rng.uniform(.51,.92) if rng.random()<.85 else rng.uniform(.27,.49)
            ps[j]=prob
            hist[j]=np.where(rng.random(H+1)<prob,y,1-y)
            # Common external misconception makes independent sources agree, but is not copying.
            hist[j,common]=1-y[common]
    return Network(hist[:,:H],y[:H],hist[:,H],int(y[H]),roots,ps,parents)

def networks(seed,n_examples,n=5,H=48,copy_prob=.45,confound=.06,fidelity=(.90,.985)):
    rng=np.random.default_rng(seed)
    return [generate(rng,n=n,H=H,copy_prob=copy_prob,confound=confound,copy_fidelity=fidelity) for _ in range(n_examples)]

def pair_features(hist,truth):
    """Pairwise stats conditional on HISTORIC verified truth; no provenance features."""
    n,H=hist.shape
    err=(hist!=truth[None,:]).astype(np.float32)
    feats=[];idx=[]
    for a in range(n):
      for b in range(a+1,n):
        x=hist[a];z=hist[b];ea=err[a];eb=err[b]
        disagreement=float(np.mean(x!=z))
        jointly_wrong=float(np.mean(ea*eb));err_a=float(ea.mean());err_b=float(eb.mean())
        exp_j=err_a*err_b
        residual=jointly_wrong-exp_j
        denom=max(1e-5,math.sqrt(err_a*(1-err_a)*err_b*(1-err_b)))
        corr=float(np.clip(residual/denom,-1,1))
        # shared mistakes are more diagnostic than shared correctness
        p_b_wrong_given_a=float((ea*eb).sum()/(ea.sum()+1))
        p_a_wrong_given_b=float((ea*eb).sum()/(eb.sum()+1))
        jaccard=float((ea*eb).sum()/(np.maximum(ea,eb).sum()+1))
        both_right=float(np.mean((1-ea)*(1-eb)))
        agreement_on_y0=float(np.mean(x[truth==0]==z[truth==0])) if np.any(truth==0) else 0.5
        agreement_on_y1=float(np.mean(x[truth==1]==z[truth==1])) if np.any(truth==1) else 0.5
        # chance-corrected agreement, shared-error run, timeseries resemblance
        wrong_together=(ea*eb)
        shared_adjacent=float((wrong_together[1:]*wrong_together[:-1]).mean()) if H>1 else 0.
        feats.append([1-disagreement, residual, corr, jaccard,err_a,err_b,
                      p_b_wrong_given_a,p_a_wrong_given_b,both_right,
                      agreement_on_y0,agreement_on_y1,shared_adjacent])
        idx.append((a,b))
    return np.asarray(feats,np.float32),idx

def as_examples(cases):
    xx=[];yy=[]
    for net in cases:
        f,pairs=pair_features(net.historical,net.verified)
        xx.append(f);yy.append(np.array([int(net.roots[a]==net.roots[b]) for a,b in pairs],np.float32))
    return np.concatenate(xx),np.concatenate(yy)

class CopyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(FEATURES,32),nn.ReLU(),nn.Linear(32,24),nn.ReLU(),nn.Linear(24,1))
    def forward(self,x):return self.layers(x).squeeze(-1)

@torch.no_grad()
def probabilities(net,x):return net(torch.from_numpy(x)).sigmoid().cpu().numpy()

def pair_stats(pred,actual):
    pred=np.asarray(pred,bool);actual=np.asarray(actual,bool)
    tp=int((pred&actual).sum());fp=int((pred&~actual).sum());fn=int((~pred&actual).sum());tn=int((~pred&~actual).sum())
    prec=tp/max(1,tp+fp);rec=tp/max(1,tp+fn)
    return dict(n=int(len(pred)),tp=tp,fp=fp,fn=fn,tn=tn,
                precision=round(prec,5),recall=round(rec,5),f1=round(2*prec*rec/max(prec+rec,1e-8),5),accuracy=round((tp+tn)/len(pred),5))

def pick_threshold(p,y):
    # Select grouping threshold on dev only (fixed F1 objective)
    vals=np.arange(.20,.951,.025)
    return float(max(vals,key=lambda t:(pair_stats(p>=t,y)['f1'],-float(t))))

def cluster(n,pairs,pred):
    """Single-link transitive grouping, *programmed*, not learned by network."""
    rep=list(range(n))
    def find(i):
        while rep[i]!=i:
            rep[i]=rep[rep[i]];i=rep[i]
        return i
    for (a,b),yes in zip(pairs,pred):
        if yes:rep[find(b)]=find(a)
    roots=[find(i) for i in range(n)]
    return [roots.index(r) for r in roots]

def cluster_purity(predicted,gold):
    n=len(gold)
    pairs=[(a,b) for a in range(n) for b in range(a+1,n)]
    return pair_stats([predicted[a]==predicted[b] for a,b in pairs],[gold[a]==gold[b] for a,b in pairs])

def group_features(net,groups):
    """Convert inferred source origins to the E124 frozen learned group API.
    Uses independent historical verification to estimate origin accuracy.
    E124 supports <=5 groups; do not truncate; n=7 stress is grouping-only.
    """
    groups=np.asarray(groups)
    unique=np.unique(groups)
    if len(unique)>T.MAX_GROUPS:raise ValueError('E124 TrustNet supports at most 5 groups')
    x=np.zeros((T.MAX_GROUPS,T.FEATURE_DIM),np.float32)
    mask=np.zeros(T.MAX_GROUPS,np.float32)
    for i,k in enumerate(unique):
        members=np.where(groups==k)[0]
        history_votes=(net.historical[members].mean(axis=0)>=.5).astype(np.int8)
        m=net.historical.shape[1]
        hits=int((history_votes==net.verified).sum())
        current=net.current[members]
        majority=int(current.mean()>=.5)
        frac=float(current.mean());copies=len(members)
        x[i]=[float(2*majority-1),(hits+1)/(m+2),min(m,40)/40,
              math.log1p(copies)/math.log(11),frac,max(frac,1-frac)]
        mask[i]=1
    return x,mask

def scored_e124(trust_net,cases,groupings):
    x=[];m=[]
    for net,groups in zip(cases,groupings):
        a,b=group_features(net,groups);x.append(a);m.append(b)
    bx=torch.from_numpy(np.stack(x));bm=torch.from_numpy(np.stack(m))
    with torch.no_grad():return trust_net(bx,bm).sigmoid().numpy()

def utility(p,y,t):return T.metrics(p,y,t)

def selection_threshold(p,y):return T.choose_threshold(p,y)

def method_groups(cases,net,thresh,base_thresholds):
    out={'neural':[],'agreement':[],'residual':[],'oracle':[],'naive':[]}
    pair_actual=[];pair_scores=[]
    for case in cases:
        f,pairs=pair_features(case.historical,case.verified)
        probs=probabilities(net,f)
        n=len(case.current)
        methods={'neural':probs>=thresh,
                 'agreement':f[:,0]>=base_thresholds['agreement'],
                 'residual':f[:,2]>=base_thresholds['residual']}
        for name,pred in methods.items():out[name].append(cluster(n,pairs,pred))
        out['oracle'].append([int(v) for v in case.roots])
        out['naive'].append(list(range(n)))
        pair_actual.extend([case.roots[a]==case.roots[b] for a,b in pairs]);pair_scores.extend(probs.tolist())
    return out,np.asarray(pair_scores),np.asarray(pair_actual)

def fit_one(seed,steps=350,train_n=1600,dev_n=500):
    torch.set_num_threads(1)
    train=networks(seed*211+3,train_n)
    dev=networks(seed*223+5,dev_n)
    X,Y=as_examples(train);DX,DY=as_examples(dev)
    torch.manual_seed(seed+125000);m=CopyNet();initial=fingerprint(m)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001)
    xx=torch.from_numpy(X);yy=torch.from_numpy(Y)
    dx=torch.from_numpy(DX);dy=torch.from_numpy(DY)
    rng=np.random.default_rng(seed*127)
    best=None;bestloss=float('inf');beststep=0;curve=[]
    for step in range(1,steps+1):
        inds=torch.from_numpy(rng.integers(len(X),size=512))
        m.train();pred=m(xx[inds]);loss=F.binary_cross_entropy_with_logits(pred,yy[inds])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%25==0:
            m.eval()
            with torch.no_grad():d=float(F.binary_cross_entropy_with_logits(m(dx),dy))
            curve.append([step,round(d,5)])
            if d<bestloss:bestloss=d;best=copy.deepcopy(m.state_dict());beststep=step
    m.load_state_dict(best);m.eval().requires_grad_(False)
    assert fingerprint(m)!=initial
    p=probabilities(m,DX);threshold=pick_threshold(p,DY)
    # two deterministic controls trained by choosing thresholds on SAME DEV labels, no test tuning
    bases={'agreement':float(max(np.arange(.55,.991,.01),key=lambda t:pair_stats(DX[:,0]>=t,DY)['f1'])),
           'residual':float(max(np.arange(-.1,.951,.025),key=lambda t:pair_stats(DX[:,2]>=t,DY)['f1']))}
    ck={'seed':seed,'state':m.state_dict(),'fingerprint':fingerprint(m),'threshold':threshold,
        'baselines':bases,'beststep':beststep,'train_n':train_n,'dev_n':dev_n,'curve':curve}
    torch.save(ck,HERE/'results'/f'seed_{seed}_copy.pt')
    return m,ck,dict(dev=pair_stats(p>=threshold,DY),params=sum(x.numel() for x in m.parameters()),beststep=beststep,
                     threshold=threshold,baseline_thresholds=bases)

def load(seed):
    ck=torch.load(HERE/'results'/f'seed_{seed}_copy.pt',weights_only=True,map_location='cpu')
    m=CopyNet();m.load_state_dict(ck['state']);m.eval().requires_grad_(False)
    assert fingerprint(m)==ck['fingerprint']
    return m,ck

def experiment(seed,net,ck,kind,ncases,n=5,H=48,copy_prob=.45,confound=.06,fidelity=(.90,.985)):
    trust,trust_ck=T.load(seed)
    assert not any(x.requires_grad for x in trust.parameters())
    dev=networks(seed*233+7,500)
    cases=networks(seed*239+17+{'main':0,'stress7':103,'short_history':207,'weak_copies':311,'confounded':409}[kind],ncases,
                   n=n,H=H,copy_prob=copy_prob,confound=confound,fidelity=fidelity)
    dev_groups,_,_=method_groups(dev,net,ck['threshold'],ck['baselines'])
    methods,prob,yy=method_groups(cases,net,ck['threshold'],ck['baselines'])
    outputs={'kind':kind,'n_networks':ncases,'n_sources':n,'history_length':H,
             'pair':{'neural':pair_stats(prob>=ck['threshold'],yy)}}
    for name,k in [('agreement',0),('residual',2)]:
        xx=[];gold=[]
        for c in cases:
            f,pairs=pair_features(c.historical,c.verified);xx.extend((f[:,k]>=ck['baselines'][name]).tolist());gold.extend([c.roots[a]==c.roots[b] for a,b in pairs])
        outputs['pair'][name]=pair_stats(xx,gold)
    for name,g in methods.items():
        cluster_stats=[cluster_purity(ids,c.roots) for ids,c in zip(g,cases)]
        outputs[name]={'after_clustering':pair_stats([False], [False]) if False else
             pair_stats([x for c,ids in zip(cases,g) for a in range(n) for b in range(a+1,n) for x in [ids[a]==ids[b]]],
                        [x for c in cases for a in range(n) for b in range(a+1,n) for x in [c.roots[a]==c.roots[b]]]),
            'exact_groups':sum(all((ids[a]==ids[b])==(c.roots[a]==c.roots[b]) for a in range(n) for b in range(a+1,n)) for c,ids in zip(cases,g))}
    if n<=5:
        truth=np.array([c.gold for c in cases]);dtruth=np.array([c.gold for c in dev]);
        for name,g in methods.items():
            p=scored_e124(trust,cases,g)
            devp=scored_e124(trust,dev,dev_groups[name])
            t=selection_threshold(devp,dtruth)
            outputs[name]['decision']=utility(p,truth,t)
            outputs[name]['decision']['mean_p1']=round(float(p.mean()),4)
        outputs['frozen_e124_fingerprint']=trust_ck['fingerprint']
    return outputs

def run(seeds=SEEDS,steps=350,train_n=1600,dev_n=500,main_n=750):
    torch.set_num_threads(1);HERE.joinpath('results').mkdir(exist_ok=True)
    report={'experiment':'E125_HIDDEN_COPY_DISCOVERY','parent':'E124 verified frozen TrustNet',
            'description':'Supervised pair-wise common-origin learning; test origin labels withheld, grouping via programmed connected components',
            'seeds':[], 'controls':{}}
    for seed in seeds:
        old,oldck=T.load(seed);oldfp=fingerprint(old)
        parent_path=ROOT/'mentra_e124'/'results'/f'seed_{seed}_trust.pt'
        original_sha=hashlib.sha256(parent_path.read_bytes()).hexdigest()
        net,ck,train=fit_one(seed,steps,train_n,dev_n)
        outputs={}
        for kind,args in [('main',dict(ncases=main_n)),('short_history',dict(ncases=350,H=16)),
                          ('weak_copies',dict(ncases=350,fidelity=(.75,.88))),
                          ('confounded',dict(ncases=350,confound=.25)),
                          ('stress7',dict(ncases=350,n=7))]:
            outputs[kind]=experiment(seed,net,ck,kind,**args)
        assert fingerprint(old)==oldfp and original_sha==hashlib.sha256(parent_path.read_bytes()).hexdigest()
        row={'seed':seed,'params':train['params'],'parent_e124_sha256':original_sha,'parent_e124_fingerprint':oldfp,
             'new_net_fingerprint':ck['fingerprint'],'train':train,'tests':outputs}
        report['seeds'].append(row)
        (HERE/'results'/f'seed_{seed}_report.json').write_text(json.dumps(row,indent=2))
        print('seed',seed,'params',train['params'],'train',train['dev'],flush=True)
        for kind,item in outputs.items():
            msg=' '.join(f"{name}:f1={item['pair']['neural']['f1']} grp={item['neural']['exact_groups']}/{item['n_networks']}" for name in ['neural'])
            print(' ',kind,msg, 'decision',item['neural'].get('decision',{}).get('utility','n/a'), 'oracle',item['oracle'].get('decision',{}).get('utility','n/a'),flush=True)
    (HERE/'results'/'summary.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--steps',type=int,default=350);p.add_argument('--train',type=int,default=1600);p.add_argument('--dev',type=int,default=500);p.add_argument('--test',type=int,default=750)
 a=p.parse_args();run(a.seeds,a.steps,a.train,a.dev,a.test)