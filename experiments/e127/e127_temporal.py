"""E127: label-free lag-aware conditional-report prediction; research-only.
No access to origin labels, parents, copy lag, latent source quality or current gold
in feature construction, self-supervised training, dev selection, or inference.
Graph grouping is programmed; verification of historical answers remains necessary.
"""
from __future__ import annotations
import sys,copy,hashlib,json,math
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'mentra_e126'),str(ROOT/'mentra_e125'),str(ROOT/'mentra_e124')]
from e127_world import networks,SCENARIOS
import e126_unsupervised as E
import e125_hidden_copies as P
import e124_trust as T
from e119_relational_transfer import fingerprint
SEEDS=(1301,1302,1303)
MODES=('clean_new','delayed','drifting','common_shock','combined','counterfactual_no_copy')
FDIM=26

class TemporalDependence(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(FDIM,32),nn.Tanh(),nn.Linear(32,24),nn.Tanh(),nn.Linear(24,4))
    def forward(self,x):return self.layers(x).softmax(-1)


def observed_features(reports,verified,a,b,take=None):
    # source A potentially copied by B with unknown lag; only reports and verified past outcomes.
    H=reports.shape[1]
    if take is None:take=np.arange(H)
    take=np.asarray(take)
    truth=verified[take]
    aa=reports[a];bb=reports[b]
    e_all=(reports[:,take]!=truth[None,:]).astype(np.float32)
    strong_common=e_all.mean(axis=0)>=.8
    w=(~strong_common).astype(np.float32)
    w=np.maximum(w,.08)
    # corrected for co-misleading events; can be biased if 4/5 copies, disclosed
    feat=[]
    for lag in (0,1,2):
        selected=take[take>=lag]
        if len(selected)<4:
            feat.extend((.5,0.,0.,.5,.5,0.));continue
        x=aa[selected-lag];y=bb[selected];correct=verified[selected]
        mask=~((reports[:,selected]!=correct[None,:]).mean(axis=0)>=.8)
        ok=(x==y).astype(np.float32)
        independent=(y==correct).astype(np.float32)
        baseline=float(independent.mean());aacc=float((x==correct).mean())
        expected=baseline*aacc+(1-baseline)*(1-aacc)
        feat.extend((float(ok.mean()),float(ok.mean()-expected),float(ok[mask].mean()) if mask.any() else .5,
                     aacc,baseline,float(mask.mean())))
    ta=(aa[take]==truth);tb=(bb[take]==truth)
    last=take[take>=max(0,int(.60*H))];first=take[take<int(.40*H)]
    def quality(i,ids):return float((reports[i,ids]==verified[ids]).mean()) if len(ids) else .5
    feat.extend((float(ta.mean()),float(tb.mean()),quality(a,last)-quality(a,first),quality(b,last)-quality(b,first),
                 float(aa[take].mean()),float(bb[take].mean()),
                 float(strong_common.mean()),float((ta&tb).mean())))
    assert len(feat)==FDIM
    return np.asarray(feat,np.float32)


def training_data(seed,n=700,H=80,train_first=48):
    # No use of hidden Network.roots, parents, source_p or current gold anywhere.
    rng=np.random.default_rng(seed);features=[];bases=[];experts=[];target=[]
    for k in range(n):
        mode=MODES[k%len(MODES)]
        case=networks(int(rng.integers(0,2**31)),1,mode,H=H)[0]
        hist=np.asarray(case.historical);verified=np.asarray(case.verified)
        early=np.arange(train_first);future=np.arange(train_first,H)
        for a in range(len(hist)):
            for b in range(len(hist)):
                if a==b:continue
                features.append(observed_features(hist,verified,a,b,early))
                p_b=(float((hist[b,early][-24:]==verified[early][-24:]).sum())+1.)/(24+2)
                base=np.where(verified[future]==1,p_b,1-p_b).astype(np.float32)
                bases.append(base)
                experts.append(np.stack([hist[a,future-lag] for lag in (0,1,2)],axis=0).astype(np.float32))
                target.append(hist[b,future].astype(np.float32))
    return tuple(torch.from_numpy(np.stack(t)) for t in (features,bases,experts,target))


def mixture_prob(weight,base,copies,eps=.07):
    cp=eps+(1-2*eps)*copies
    return torch.clamp(weight[:,0,None]*base+(weight[:,1:,None]*cp).sum(dim=1),1e-5,1-1e-5)


def fit(seed,steps=350,ntrain=700,ndev=140):
    torch.set_num_threads(1)
    torch.manual_seed(seed+127000);m=TemporalDependence();initial=fingerprint(m)
    train=training_data(seed*311+7,ntrain)
    dev=training_data(seed*317+27,ndev)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001)
    rng=np.random.default_rng(seed*941);best=None;bestloss=float('inf');beststep=0;history=[]
    for t in range(1,steps+1):
        ids=torch.from_numpy(rng.integers(0,len(train[0]),size=320))
        f,b,c,y=[v[ids] for v in train]
        m.train();p=mixture_prob(m(f),b,c)
        loss=F.binary_cross_entropy(p,y)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if t%25==0:
            m.eval()
            with torch.no_grad():
                nll=float(F.binary_cross_entropy(mixture_prob(m(dev[0]),dev[1],dev[2]),dev[3]))
            history.append([t,round(nll,6)])
            if nll<bestloss:bestloss=nll;beststep=t;best=copy.deepcopy(m.state_dict())
    m.load_state_dict(best);m.eval().requires_grad_(False)
    assert fingerprint(m)!=initial
    ck={'seed':seed,'state':m.state_dict(),'fingerprint':fingerprint(m),
        'old_init_fingerprint':initial,'new_params':sum(x.numel() for x in m.parameters()),
        'best_step':beststep,'dev_report_prediction_nll':bestloss,
        'train_count':ntrain,'dev_count':ndev,'training_target':'later verified historical reports only (not source groups)',
        'mixture_components':'independent + copy lag0 + copy lag1 + copy lag2',
        'train_curve':history,'group_threshold':.50}
    (HERE/'results').mkdir(exist_ok=True)
    torch.save(ck,HERE/'results'/f'seed_{seed}_temporal.pt')
    return m,ck

def load(seed):
    ck=torch.load(HERE/'results'/f'seed_{seed}_temporal.pt',map_location='cpu',weights_only=True)
    m=TemporalDependence();m.load_state_dict(ck['state']);m.eval().requires_grad_(False)
    assert fingerprint(m)==ck['fingerprint']
    return m,ck

@torch.no_grad()
def temporal_group(case,m,thresh=.5):
    hist=np.asarray(case.historical); truth=np.asarray(case.verified)
    features=[];orient=[]
    for a in range(len(hist)):
        for b in range(len(hist)):
            if a!=b:
                features.append(observed_features(hist,truth,a,b));orient.append((a,b))
    q=m(torch.from_numpy(np.stack(features))).numpy()
    dirs={(a,b):float(1-p[0]) for (a,b),p in zip(orient,q)}
    pairs=[(a,b) for a in range(len(hist)) for b in range(a+1,len(hist))]
    scores=np.array([max(dirs[a,b],dirs[b,a]) for a,b in pairs])
    return P.cluster(len(hist),pairs,scores>=thresh),scores


def score(seed,model=None,ck=None,count=180):
    torch.set_num_threads(1)
    if model is None:model,ck=load(seed)
    old,eck=E.load(seed);sup,sck=P.load(seed);trust,tck=T.load(seed)
    frozen=(fingerprint(old),fingerprint(sup),fingerprint(trust))
    result={'seed':seed,'new_fingerprint':ck['fingerprint'],'old_fingerprints':frozen,'tests':{}}
    # Predeclare test test RNG separate from training/dev; no threshold from ground-truth group IDs.
    for j,mode in enumerate(MODES):
        cases=networks(seed*327+71+103*j,count,mode,H=80)
        methods={'E127_new':[],'E126_frozen':[],'E125_supervised':[],'pearson_fixed':[],'independent':[],'gold_privileged':[]}
        for c in cases:
            g,_=temporal_group(c,model)
            methods['E127_new'].append(g)
            f,pairs=E.sym_features(c.historical,c.verified)
            q=old(torch.from_numpy(f)).numpy()
            methods['E126_frozen'].append(P.cluster(len(c.current),pairs,q>=.5))
            sf,_=P.pair_features(c.historical,c.verified)
            sq=P.probabilities(sup,sf)
            methods['E125_supervised'].append(P.cluster(len(c.current),pairs,sq>=sck['threshold']))
            methods['pearson_fixed'].append(P.cluster(len(c.current),pairs,f[:,2]>=.38))
            methods['independent'].append(list(range(len(c.current))))
            methods['gold_privileged'].append([int(k) for k in c.roots])
        result['tests'][mode]={name:{'exact_groups':E.exact_groups(cases,groups),'total':count,
              'pair_f1':E.pair_f1(cases,groups)['f1']} for name,groups in methods.items()}
        print('test',seed,mode,[(k,d['exact_groups']) for k,d in result['tests'][mode].items()],flush=True)
    assert frozen==(fingerprint(old),fingerprint(sup),fingerprint(trust))
    return result

if __name__=='__main__':
    summaries=[]
    for seed in SEEDS:
        m,ck=fit(seed)
        print('trained',seed,'step',ck['best_step'],'dev nll',ck['dev_report_prediction_nll'],'params',ck['new_params'],flush=True)
        summaries.append(score(seed,m,ck))
    (HERE/'results'/'summary.json').write_text(json.dumps({'runs':summaries},indent=2))