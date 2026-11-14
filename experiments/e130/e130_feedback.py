"""Mentra E130: stand-alone, synthetic feedback-adaptation feasibility test.
Not an E129 checkpoint continuation. No existing Mentra weights loaded.
All candidate methods see identical observable evidence and the same audited feedback.
"""
from __future__ import annotations
import copy, hashlib, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import SGDClassifier
from scipy.stats import binom

ROOT=Path(__file__).parent
MODES=('ordinary','sparse','drift','shocks','twohop','no_copy','broadcast')
TEST_MODES=('ordinary','sparse','drift','shocks','twohop','no_copy','broadcast','near_zero')
N=5
PAIRS=[(a,b) for a in range(N) for b in range(N) if a!=b]
T=170

def world(rng,mode,shift=False):
    """Simulator uses hidden direct-copy links ONLY for labels and generation.
    Shift changes persistence/shock/leak and probe behavior; train never sees it.
    """
    assert mode in TEST_MODES
    truth=np.empty(T,np.int8); truth[0]=rng.integers(2)
    persistence=.81 if shift else .58
    for t in range(1,T):truth[t]=truth[t-1] if rng.random()<persistence else 1-truth[t-1]
    qual=np.clip(rng.uniform(.50,.95,(N,1))+rng.normal(0,.021 if (shift or mode=='drift') else .006,(N,T)).cumsum(1),.2,.98)
    natural=np.where(rng.random((N,T))<qual,truth,1-truth).astype(np.int8)
    shock=np.zeros(T,bool)
    if mode in ('shocks','broadcast','no_copy','near_zero'):
        for t in range(1,T):
            shock[t]=rng.random()<(.11 if shift else .06) or (shock[t-1] and rng.random()<.70)
        natural[:,shock]=1-truth[shock]
    order=rng.permutation(N)
    parent=np.full(N,-1,int); lag=np.zeros(N,int)
    if mode not in ('no_copy','broadcast','near_zero'):
        for j in range(2,N):
            b=order[j]
            if rng.random()<(.70 if shift else .77):
                parent[b]=int(rng.choice(order[:j] if mode=='twohop' else order[:2]))
                lag[b]=int(rng.integers(0,3))
    density={'ordinary':.60,'sparse':.22,'drift':.33,'shocks':.25,'twohop':.35,'no_copy':.22,'broadcast':.27,'near_zero':.065}[mode]
    if shift:density*=.75
    probes=np.where(rng.random(T)<density,rng.integers(N,size=T),-1)
    canary=rng.integers(0,2,T)
    report=np.empty_like(natural)
    leaks={}
    if mode=='broadcast':
        for t in np.flatnonzero(probes>=0):
            if rng.random()<(.8 if shift else .55):
                recipient=int(rng.choice([x for x in range(N) if x!=probes[t]]))
                tt=min(T-1,t+int(rng.integers(0,3)))
                leaks.setdefault(tt,[]).append((recipient,int(canary[t])))
    fidelity=rng.uniform(.72,.98,N)
    for t in range(T):
        for b in order:
            b=int(b); value=int(natural[b,t]); a=parent[b]; tt=t-lag[b]
            if a>=0 and tt>=0 and rng.random()<fidelity[b]:value=int(report[a,tt])
            if probes[t]==b:value=int(canary[t])
            report[b,t]=value
        for b,v in leaks.get(t,[]):report[b,t]=v
    return report,probes,canary,truth,parent

def features(w):
    report,probes,canary,truth,parent=w
    X=[]; P=[]; Y=[]
    for a,b in PAIRS:
        row=[]; pvals=[]; zvals=[]
        for k in range(3):
            ids=np.arange(T-k)
            ids=ids[(probes[ids]==a)&(probes[ids+k]!=b)]
            n=len(ids); matches=int((canary[ids]==report[b,ids+k]).sum())
            p=float(binom.sf(matches-1,n,.5)) if n else 1.
            z=(matches-.5*n)/max(np.sqrt(n*.25),1.)
            row.extend([n/40.,z/6.,matches/max(n,1),-np.log10(max(p,1.e-15))/10.])
            pvals.append(p);zvals.append(z)
        # Observable previously verified history and report-matching statistics.
        for k in (0,1,2):
            u,v=report[a,:T-k],report[b,k:]
            row.extend([float((u==v).mean()),float(((u==v)&(u!=truth[:T-k])).mean())])
        row.extend([float((report[a]==truth).mean()),float((report[b]==truth).mean()),
                    float((probes>=0).mean()),float(max(zvals)-np.median(zvals)) / 6.])
        X.append(row);P.append(pvals);Y.append(int(parent[b]==a))
    return np.array(X,np.float32),np.array(Y,np.int8),np.array(P,np.float64)

def dataset(seed, per_mode, split, shift=False):
    rng=np.random.default_rng(seed*100003+{'warm':23,'feedback':47,'dev':73,'test':97}[split])
    modes=TEST_MODES if split=='test' else MODES
    records=[]
    for mode in modes:
        for _ in range(per_mode):
            w=world(rng,mode,shift)
            x,y,p=features(w)
            records.append((x,y,p,mode))
    rng.shuffle(records)
    x=np.concatenate([v[0] for v in records]); y=np.concatenate([v[1] for v in records]);p=np.concatenate([v[2] for v in records]);
    m=np.repeat([v[3] for v in records],len(PAIRS))
    return {'X':x,'y':y,'p':p,'modes':m,'networks':len(records),'network_size':len(PAIRS)}

class NeuralGate(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(22,24),nn.Tanh(),nn.Linear(24,12),nn.Tanh(),nn.Linear(12,1))
    def forward(self,x):return self.net(x).reshape(-1)

def prob(model,x):
    model.eval()
    with torch.no_grad():return torch.sigmoid(model(torch.from_numpy(x))).numpy()

def choose_threshold(scores,dv,fp_limit=.006):
    # Selection only on DEV. All abstaining scores receive constant +.1 utility.
    y=dv['y'];m=dv['modes'];null=np.isin(m,['no_copy','broadcast']); neg=y==0
    best=(-1e9,1.00001,0,0)
    for t in np.r_[1.00001,np.linspace(.50,.999,120),np.unique(np.round(scores,4))]:
        pred=scores>=t;fp=int((pred&neg).sum());fp_null=int((pred&null).sum());tp=int((pred&(y==1)).sum());
        if fp>fp_limit*neg.sum() or fp_null>int(.01*null.sum()):continue
        gain=tp*.9-fp*3.1 # compared to abstain +0.1
        if gain>best[0]:best=(gain,float(t),tp,fp)
    return best[1]

def summarize(scores,t,data):
    y=data['y'];p=scores>=t;tp=int((p&(y==1)).sum());fp=int((p&(y==0)).sum());
    w=data['network_size'];nn=len(y)//w
    null_networks_with_fp=sum(int((p[i*w:(i+1)*w] & (y[i*w:(i+1)*w]==0)).any())
                             for i in range(nn) if data['modes'][i*w] in ('no_copy','broadcast','near_zero'))
    return dict(tp=tp,fp=fp,fn=int(((~p)&(y==1)).sum()),tn=int(((~p)&(y==0)).sum()),
         precision=round(tp/max(tp+fp,1),5),recall=round(tp/max(int(y.sum()),1),5),
         utility=round((tp*1-fp*3+(~p).sum()*.1)/len(y),6),
         null_networks_with_fp=null_networks_with_fp)

def train(seed, warm, feedback, dev, test, updates=240):
    torch.set_num_threads(1);torch.manual_seed(seed+23018)
    rng=np.random.default_rng(seed+31)
    xw=torch.from_numpy(warm['X']);yw=torch.from_numpy(warm['y'].astype(np.float32))
    net=NeuralGate();opt=torch.optim.Adam(net.parameters(),lr=.003)
    pos=np.where(warm['y']==1)[0];neg=np.where(warm['y']==0)[0]
    for _ in range(updates):
        idx=np.r_[rng.choice(pos,96,replace=True),rng.choice(neg,192,replace=True)];rng.shuffle(idx)
        net.train();loss=F.binary_cross_entropy_with_logits(net(xw[idx]),yw[idx]);opt.zero_grad();loss.backward();opt.step()
    initial_state=copy.deepcopy(net.state_dict()); initial_hash=hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in net.state_dict().values())).hexdigest()
    logistic=SGDClassifier(loss='log_loss',alpha=.0003,learning_rate='optimal',random_state=seed,average=True)
    # Same fully-labelled warmup, followed by same selective stream feedback.
    perm=rng.permutation(len(warm['y']))
    logistic.partial_fit(warm['X'][perm],warm['y'][perm],classes=[0,1])
    static_logit=copy.deepcopy(logistic)
    # Negative control: identical feedback examples and optimizer steps, but
    # shuffled feedback labels. Does real verified feedback matter?
    shuffled_net=NeuralGate();shuffled_net.load_state_dict(initial_state)
    shuffled_opt=torch.optim.Adam(shuffled_net.parameters(),lr=.003)
    shuffled_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
    # Feedback policy fixed before updates: audit 30% of every new network plus
    # every existing neural claim (0.9). Verification labels arrive only afterward.
    xf=feedback['X'];yf=feedback['y'];yp=rng.permutation(yf);audited=0;true_pos=0;false_pos=0
    for start in range(0,len(yf),20*6):
        end=min(start+20*6,len(yf)); before=prob(net,xf[start:end]);
        select=(rng.random(end-start)<.30)|(before>=.90)
        idx=np.flatnonzero(select)+start
        if len(idx)==0:continue
        audited+=len(idx);true_pos+=int(yf[idx].sum());false_pos+=int((1-yf[idx]).sum())
        # One or two actual weight updates per verified feedback batch.
        for _ in range(2):
            x=torch.from_numpy(xf[idx]);y=torch.from_numpy(yf[idx].astype(np.float32));
            net.train();loss=F.binary_cross_entropy_with_logits(net(x),y);opt.zero_grad();loss.backward();opt.step()
            shuffled_net.train();yp_tensor=torch.from_numpy(yp[idx].astype(np.float32))
            loss_bad=F.binary_cross_entropy_with_logits(shuffled_net(x),yp_tensor)
            shuffled_opt.zero_grad();loss_bad.backward();shuffled_opt.step()
        logistic.partial_fit(xf[idx],yf[idx])
    final_hash=hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in net.state_dict().values())).hexdigest()
    assert initial_hash!=final_hash and all(torch.equal(t,initial_state[k]) for k,t in initial_state.items())
    frozen_net=NeuralGate();frozen_net.load_state_dict(initial_state)
    methods=[('neural_before',prob(frozen_net,dev['X']),prob(frozen_net,test['X'])),
             ('neural_after',prob(net,dev['X']),prob(net,test['X'])),
             ('shuffled_feedback',prob(shuffled_net,dev['X']),prob(shuffled_net,test['X'])),
             ('logistic_before',static_logit.predict_proba(dev['X'])[:,1],static_logit.predict_proba(test['X'])[:,1]),
             ('logistic_after',logistic.predict_proba(dev['X'])[:,1],logistic.predict_proba(test['X'])[:,1]),
             ('exact_bonferroni',1-np.minimum(dev['p'].min(1)*60,1),1-np.minimum(test['p'].min(1)*60,1))]
    result={}
    for name,ds,ts in methods:
        threshold=.95 if name=='exact_bonferroni' else choose_threshold(ds,dev)
        result[name]={'threshold':float(threshold),'dev':summarize(ds,threshold,dev),'test':summarize(ts,threshold,test)}
    return dict(seed=seed,counts={'warm':warm['networks'],'feedback':feedback['networks'],'dev':dev['networks'],'test':test['networks'],
                                'feedback_audited':audited,'feedback_true':true_pos,'feedback_other':false_pos},
                initial_weight_hash=initial_hash,post_feedback_weight_hash=final_hash,results=result)

def main():
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--quick',action='store_true');args=a.parse_args()
    rows=[]
    for seed in (1301,1302,1303):
        warm=dataset(seed,24 if args.quick else 65,'warm'); fb=dataset(seed,24 if args.quick else 65,'feedback');
        dv=dataset(seed,18 if args.quick else 35,'dev');te=dataset(seed,18 if args.quick else 65,'test',shift=True)
        result=train(seed,warm,fb,dv,te,updates=85 if args.quick else 240)
        rows.append(result)
        print('SEED',seed,'feedback',result['counts']['feedback_audited'],[(k,v['test']['tp'],v['test']['fp']) for k,v in result['results'].items()],flush=True)
    output={'experiment':'E130_FROZEN_VS_FEEDBACK_STANDALONE','provenance':'standalone reimplementation, NO E129 checkpoint available, no official Mentra lineage',
            'splits':{'train_feedback_dev':'E130 local simulator','test':'E130 shifted simulator same codebase, no independent author'},
            'decision':'assert direct-copy relationship only if calibrated posterior threshold met; otherwise abstain',
            'verification':'feedback labels sampled by 30% random audits plus predictions >=0.90, revealed only AFTER inference',
            'seeds':rows}
    out=ROOT/('results_quick.json' if args.quick else 'results.json');out.write_text(json.dumps(output,indent=2))
    print('SAVED',out)

if __name__=='__main__':main()
