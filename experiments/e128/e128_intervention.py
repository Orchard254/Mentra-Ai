"""E128: Randomized source-specific interventions and learned directional influence.
E128 learns WITHOUT copying labels; only observed reports, randomized injected values,
and independently verified *historical* truth are optimizer inputs.
Copying graph and leak channel are sealed in simulation, used for scoring only.
This is an E106-surrogate-lineage research experiment, NOT the official Academy.
"""
from __future__ import annotations
import copy, hashlib, json, math, sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent.parent
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'mentra_e127'),str(ROOT/'mentra_e126'),str(ROOT/'mentra_e125'),str(ROOT/'mentra_e124'),str(ROOT/'mentra_e119')]
import e127_temporal as E127
import e124_trust as E124
import e125_hidden_copies as E125
import e126_unsupervised as E126
from e119_relational_transfer import fingerprint

SEEDS=(1301,1302,1303)
MODES=('instant','delayed','drift','shared_shock','combined','no_copy','leak')
FEAT=18
LAGS=(0,1,2)

@dataclass
class World:
    reports:np.ndarray        # [5,T] OBSERVABLE historical reports
    verified:np.ndarray       # [T] independently verified historical truth
    probes:np.ndarray         # [T] randomized recipient, -1 when none; OBSERVABLE
    canaries:np.ndarray       # [T] randomized binary information, independent of truth; OBSERVABLE
    parents:np.ndarray        # [5] HIDDEN true copying parent; EVALUATION ONLY
    lags:np.ndarray           # [5] HIDDEN copying lag; EVALUATION ONLY
    leaks:np.ndarray          # [T] HIDDEN common-channel contamination; EVALUATION ONLY
    mode:str

def world(rng,mode='combined',n=5,T=240):
    assert mode in MODES and n==5 and T>=180
    cfg={'instant':(0, .96, .035, .0), 'delayed':(2,.94,.035,.08),
         'drift':(2,.92,.06,.65),'shared_shock':(2,.88,.25,.2),
         'combined':(2,.78,.22,.68),'no_copy':(2,.94,.28,.5),
         'leak':(2,.94,.27,.60)}
    maxlag,fid,shockp,driftp=cfg[mode]
    truth=rng.integers(0,2,size=T,dtype=np.int8)
    for t in range(1,T):
        if rng.random()<.17:truth[t]=truth[t-1]
    shocks=rng.random(T)<shockp
    # Long shocks cause independent reporters to agree on the same wrong answer.
    for k in range(1,T):
        if shocks[k-1] and rng.random()<.42:shocks[k]=True
    natural=np.empty((n,T),dtype=np.int8)
    change=int(rng.integers(T//3,2*T//3))
    for s in range(n):
        p=float(rng.uniform(.55,.95)) if rng.random()<.87 else float(rng.uniform(.26,.48))
        p2=p
        if rng.random()<driftp:p2=float(rng.uniform(.25,.48)) if p>.50 else float(rng.uniform(.72,.95))
        q=np.where(np.arange(T)<change,p,p2)
        natural[s]=np.where(rng.random(T)<q,truth,1-truth)
        natural[s,shocks]=1-truth[shocks]
    # Forest with one-hop root->follower edges. This makes intervention-based
    # DIRECTION identifiable when the canary is truly restricted to one source.
    num_root=int(rng.integers(2,4))
    parents=np.full(n,-1,dtype=np.int8)
    lags=np.zeros(n,dtype=np.int8)
    for s in range(num_root,n):
        if mode not in ('no_copy','leak') and rng.random()<.87:
            parents[s]=int(rng.integers(0,num_root))
            lags[s]=(int(rng.integers(1,3)) if mode=='delayed' else (int(rng.integers(0,maxlag+1)) if maxlag else 0))
    # Balanced random interventions, with genuinely random canary bits.
    probes=np.full(T,-1,dtype=np.int8)
    canaries=rng.integers(0,2,T,dtype=np.int8)
    blocks=np.arange(T);rng.shuffle(blocks)
    # Every source exposed a comparable number of times, assignments independent of data.
    shuffled=np.tile(np.arange(n,dtype=np.int8),int(np.ceil(T/n)))[:T]
    rng.shuffle(shuffled)
    probes[:]=np.where(rng.random(T)<.90,shuffled,-1)
    # Ensure early/future have adequate randomized sample sizes.
    reports=natural.copy();leaks=np.full(T,-1,dtype=np.int8)
    # A contaminated intervention can be broadcast separately. This is a
    # deliberately violated exclusion restriction, NOT a copying edge.
    broadcast={}
    if mode=='leak':
        for tt in range(T):
            if probes[tt]<0 or rng.random()>=.88:continue
            lag=int(rng.integers(0,3));destination=tt+lag
            if destination>=T:continue
            recipients=[z for z in range(n) if z!=probes[tt]]
            receiver=int(rng.choice(recipients))
            broadcast.setdefault(destination,[]).append((receiver,int(canaries[tt])))
            leaks[tt]=receiver
    # Copy fidelity varies by child but is hidden.
    fidelity=np.array([float(rng.uniform(fid-.035,min(.995,fid+.035))) for _ in range(n)])
    for t in range(T):
        for s in range(n):
            if parents[s]>=0:
                lag=int(lags[s]);p=int(parents[s]);
                if t>=lag and rng.random()<fidelity[s]:reports[s,t]=reports[p,t-lag]
                else:reports[s,t]=natural[s,t]
            if probes[t]==s:reports[s,t]=canaries[t]
        for receiver,bit in broadcast.get(t,[]):reports[receiver,t]=bit
    # Shuffle anonymous source IDs AFTER generating the causal mechanism.
    perm=rng.permutation(n);inv=np.argsort(perm)
    oldpar=parents.copy();parents=parents[perm]
    parents=np.array([int(inv[x]) if x>=0 else -1 for x in parents],dtype=np.int8)
    probes=np.array([int(inv[x]) if x>=0 else -1 for x in probes],dtype=np.int8)
    leaks=np.array([int(inv[x]) if x>=0 else -1 for x in leaks],dtype=np.int8)
    return World(reports[perm],truth,probes,canaries,parents,lags[perm],leaks,mode)

def cases(seed,n,mode,T=240):
    rng=np.random.default_rng(seed)
    return [world(rng,mode,T=T) for _ in range(n)]

def ordered_pairs(n=5):
    return [(a,b) for a in range(n) for b in range(n) if a!=b]


def feature(c:World,a:int,b:int,stop:int=120):
    # No hidden parents/lags/leaks are read. Historical truth is permitted because
    # reports are from historical, already verified cases.
    H=min(stop,c.reports.shape[1]);truth=c.verified[:H]
    aa=c.reports[a,:H];bb=c.reports[b,:H]
    out=[];inter=[];matches=[]
    for lag in LAGS:
        idx=np.arange(0,H-lag)
        treated=(c.probes[idx]==a)&(c.probes[idx+lag]!=b)
        k=idx[treated]
        if len(k):
            agree=(c.canaries[k]==c.reports[b,k+lag])
            frac=float(agree.mean())
            # Effect relative to chance under randomized binary canaries.
            corr=2*frac-1
            count=len(k)/max(H/5,1)
        else:frac=.5;corr=0;count=0
        matches.append(frac);inter.append(count)
        non=c.probes[idx]!=a
        x=aa[idx[non]];y=bb[idx[non]+lag]
        raw=float((x==y).mean()) if len(x) else .5
        out.extend((corr,frac,count,raw))
    err_a=(aa!=truth);err_b=(bb!=truth)
    # Source quality and shared outside-event error controls; 6 more features.
    out.extend((float(err_a.mean()),float(err_b.mean()),
                float((err_a & err_b).mean()),
                float((err_a[-H//3:]).mean()-(err_a[:H//3]).mean()),
                float((err_b[-H//3:]).mean()-(err_b[:H//3]).mean()),
                float((c.probes[:H]>=0).mean())))
    assert len(out)==FEAT
    return np.asarray(out,np.float32)

def pair_training_case(c:World,cut:int=120):
    """Only observed early history and later REPORTS as prediction targets.
    HIDDEN copy parents and leaked-channel labels are not accessed.
    """
    n,T=c.reports.shape;pairs=ordered_pairs(n)
    fea=[];bases=[];components=[];targets=[];masks=[]
    k=np.arange(cut,T)
    for a,b in pairs:
        fea.append(feature(c,a,b,cut))
        p_correct=(float((c.reports[b,cut-48:cut]==c.verified[cut-48:cut]).sum())+2)/(48+4)
        base=np.where(c.verified[k]==1,p_correct,1-p_correct).astype(np.float32)
        cp=[]
        for lag in LAGS:
            prev=k-lag
            exposed=(c.probes[prev]==a)
            pt=np.where(exposed,.065+.87*c.canaries[prev],base)
            cp.append(pt.astype(np.float32))
        bases.append(base);components.append(np.stack(cp));targets.append(c.reports[b,k].astype(np.float32))
        masks.append((c.probes[k]!=b).astype(np.float32))
    return (np.stack(fea),np.stack(bases),np.stack(components),np.stack(targets),np.stack(masks))

def dataset(seed,n_each=130,cut=120):
    rng=np.random.default_rng(seed)
    combined=[]
    for mod in MODES:
        # Training includes contaminated probes and no-copy cases without
        # knowing which are which in model input / loss.
        for i in range(n_each):
            x=world(rng,mod)
            combined.append(pair_training_case(x,cut=cut))
    outputs=[np.concatenate([c[j] for c in combined]) for j in range(5)]
    return tuple(torch.from_numpy(t) for t in outputs)

class InterventionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(FEAT,40),nn.Tanh(),
                                  nn.Linear(40,24),nn.Tanh(),nn.Linear(24,4))
    def forward(self,features):return self.layers(features).softmax(-1)

def mixture(q,base,components):
    # q[:,0] is no causal influence, q[:,1:] is lag0/1/2 influence.
    val=q[:,0,None]*base+(q[:,1:,None]*components).sum(dim=1)
    return torch.clamp(val,1e-4,1-1e-4)

def fit(seed,steps=300,ntrain=125,ndev=35):
    torch.set_num_threads(1);torch.manual_seed(seed+128000)
    model=InterventionNet();before=fingerprint(model)
    train=dataset(seed*431+59,ntrain);dev=dataset(seed*433+63,ndev)
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.0001)
    rng=np.random.default_rng(seed*47);best=float('inf');best_params=None;best_step=0;curve=[]
    for step in range(1,steps+1):
        idx=torch.from_numpy(rng.integers(0,len(train[0]),size=320))
        X,B,C,Y,M=[v[idx] for v in train]
        pred=mixture(model(X),B,C)
        loss=F.binary_cross_entropy(pred,Y,reduction='none')
        loss=(loss*M).sum()/M.sum()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%25==0:
            model.eval()
            with torch.no_grad():
                dv=mixture(model(dev[0]),dev[1],dev[2]); raw=F.binary_cross_entropy(dv,dev[3],reduction='none')
                d=float((raw*dev[4]).sum()/dev[4].sum())
            curve.append([step,round(d,6)])
            if d<best:best=d;best_step=step;best_params=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_params);model.eval().requires_grad_(False)
    assert fingerprint(model)!=before
    ck={'seed':seed,'weights':model.state_dict(),'fingerprint':fingerprint(model),
        'initial_fingerprint':before,'trainable':sum(p.numel() for p in model.parameters()),
        'train_networks':ntrain*len(MODES),'dev_networks':ndev*len(MODES),
        'loss':'predict held-out historical reports from randomized probes, no copy labels',
        'best_step':best_step,'dev_predictive_nll':best,'curve':curve,'fixed_decision_threshold':.50}
    HERE.joinpath('results').mkdir(exist_ok=True)
    torch.save(ck,HERE/'results'/f'seed_{seed}_intervention.pt')
    return model,ck

def load(seed):
    ck=torch.load(HERE/'results'/f'seed_{seed}_intervention.pt',map_location='cpu',weights_only=True)
    model=InterventionNet();model.load_state_dict(ck['weights']);model.eval().requires_grad_(False)
    assert fingerprint(model)==ck['fingerprint']
    return model,ck

@torch.no_grad()
def predicted(model,c,stop=120):
    pairs=ordered_pairs(len(c.reports))
    x=np.stack([feature(c,a,b,stop) for a,b in pairs])
    q=model(torch.from_numpy(x)).numpy()
    # Do NOT tune threshold from gold copying labels. .5 fixed a priori.
    pred=(1-q[:,0])>=.5
    lags=np.argmax(q[:,1:],axis=1)
    return pairs,q,pred,lags

def classical_randomization(c,stop=120,family_alpha=.05):
    """Exact one-sided binomial tail under isolated random binary canaries.
    Predeclared familywise Bonferroni correction 20 directed pairs x 3 lags.
    No copied-source teacher labels or fitted model parameters.
    """
    from scipy.stats import binom
    pairs=ordered_pairs(len(c.reports));yes=[];bestlags=[];raw=[]
    for a,b in pairs:
        stats=[]
        for lag in LAGS:
            idx=np.arange(0,stop-lag)
            sel=(c.probes[idx]==a)&(c.probes[idx+lag]!=b)
            k=idx[sel];n=len(k)
            hits=int((c.canaries[k]==c.reports[b,k+lag]).sum())
            p=float(binom.sf(hits-1,n,.5)) if n else 1.
            stats.append(p)
        best=int(np.argmin(stats));bestlags.append(best);raw.append(min(stats))
        yes.append(min(stats)<family_alpha/(len(pairs)*len(LAGS)))
    return pairs,np.asarray(yes),np.asarray(bestlags),np.asarray(raw)

def direction_metric(c,pairs,pred,lag_guess=None):
    gold=np.array([c.parents[b]==a for a,b in pairs],bool)
    pred=np.asarray(pred,bool)
    tp=int((gold&pred).sum());fp=int((~gold&pred).sum());fn=int((gold&~pred).sum());tn=int((~gold&~pred).sum())
    exact=bool(np.array_equal(pred,gold))
    v={'tp':tp,'fp':fp,'fn':fn,'tn':tn,'exact_directed_network':int(exact),
        'true_edges':int(gold.sum()),'pred_edges':int(pred.sum())}
    if lag_guess is not None:
        lg=np.array([int(c.lags[b]) for a,b in pairs]);ok=gold&pred
        v['correct_lag_given_detected_true_edge']=int((ok&(np.asarray(lag_guess)==lg)).sum())
        v['detected_true_edges_for_lag']=int(ok.sum())
    return v

def evaluate_seed(seed,n=125,model=None,modes=MODES,save_details=False):
    if model is None:model,_=load(seed)
    # Actual E127 E126 E125 E124 files loaded, fingerprints checked, never updated.
    old127,ck127=E127.load(seed)
    old126,ck126=E126.load(seed)
    old125,ck125=E125.load(seed)
    old124,ck124=E124.load(seed)
    before=[fingerprint(x) for x in (old127,old126,old125,old124)]
    result={'seed':seed,'frozen_parent_fingerprints':before,'modes':{}}
    for j,mode in enumerate(modes):
        rng=np.random.default_rng(seed*781+80001+j*167)
        stats={'neural':{'tp':0,'fp':0,'fn':0,'tn':0,'exact_directed_network':0,'correct_lag_given_detected_true_edge':0,'detected_true_edges_for_lag':0},
               'randomized_binomial':{'tp':0,'fp':0,'fn':0,'tn':0,'exact_directed_network':0,'correct_lag_given_detected_true_edge':0,'detected_true_edges_for_lag':0},
               'no_edges':{'tp':0,'fp':0,'fn':0,'tn':0,'exact_directed_network':0},'gold':{'tp':0,'fp':0,'fn':0,'tn':0,'exact_directed_network':0}}
        failures=[]
        for k in range(n):
            c=world(rng,mode)
            pairs,q,pred,lags=predicted(model,c)
            pp,base,blags,pvals=classical_randomization(c)
            assert pairs==pp
            tests={'neural':direction_metric(c,pairs,pred,lags),
                   'randomized_binomial':direction_metric(c,pairs,base,blags),
                   'no_edges':direction_metric(c,pairs,np.zeros(len(pairs),bool)),
                   'gold':direction_metric(c,pairs,[c.parents[b]==a for a,b in pairs])}
            for name,data in tests.items():
                for metric,count in data.items():
                    stats[name][metric]=stats[name].get(metric,0)+count
            if not tests['neural']['exact_directed_network'] and len(failures)<4:
                failures.append({'case':k,'true_edges':[[int(a),int(b),int(c.lags[b])] for a,b in pairs if c.parents[b]==a],
                                 'pred_edges':[[int(a),int(b),int(l)] for (a,b),pr,l in zip(pairs,pred,lags) if pr],
                                 'classical_edges':[[int(a),int(b),int(l)] for (a,b),pr,l in zip(pairs,base,blags) if pr]})
        result['modes'][mode]={'n':n,'stats':stats,'sample_failures':failures}
        print('test',seed,mode,'E128',stats['neural']['exact_directed_network'],'stat',stats['randomized_binomial']['exact_directed_network'],'/',n,flush=True)
    assert before==[fingerprint(x) for x in (old127,old126,old125,old124)]
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=1301);p.add_argument('--steps',type=int,default=300);p.add_argument('--ntrain',type=int,default=125);p.add_argument('--ndev',type=int,default=35);p.add_argument('--ntest',type=int,default=125)
    args=p.parse_args()
    m,ck=fit(args.seed,args.steps,args.ntrain,args.ndev)
    print('trained',args.seed,ck['fingerprint'],ck['trainable'],ck['best_step'],flush=True)
    z=evaluate_seed(args.seed,args.ntest,m)
    HERE.joinpath('results',f'seed_{args.seed}_report.json').write_text(json.dumps(z,indent=2))