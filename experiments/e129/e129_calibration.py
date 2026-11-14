"""Mentra E129: supervised evidence calibration after E128's sparse-probe failure.

Only NEW EvidenceGate weights update. The actual E128 model and all earlier
saved checkpoints are frozen. Calibration DOES use hidden copy-edge truth for
training/DEV, unlike E128. A third heldout generator is never accessed here.
No test-time target or hidden group labels enter features or inference.
"""
from __future__ import annotations
import copy, hashlib, json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'mentra_e128'),str(ROOT/'mentra_e127'),str(ROOT/'mentra_e126'),str(ROOT/'mentra_e125'),str(ROOT/'mentra_e124')]
import e128_intervention as E128
import e129_dev_world as DEV
from e119_relational_transfer import fingerprint
SEEDS=(1301,1302,1303)
FEAT=38

class EvidenceGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(FEAT,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def extract(c,old_model,H=200):
    """Only public, previously verified history, randomized probes and report bits.
    Returns features and exact-test statistics; gold returned separately by
    dataset constructor, never exposed to the network at inference.
    """
    assert H <= c.reports.shape[1]
    pairs=E128.ordered_pairs(5)
    raw=np.stack([E128.feature(c,a,b,H) for a,b in pairs]).astype(np.float32)
    with torch.no_grad():q=old_model(torch.from_numpy(raw)).numpy()
    rows=[];counts=[];ps=[];lag_scores=[]
    for (a,b),rf,prob in zip(pairs,raw,q):
        chunks=[];pp=[];nn=[];z=[]
        for lag in range(3):
            idx=np.arange(H-lag)
            idx=idx[(c.probes[idx]==a)&(c.probes[idx+lag]!=b)]
            n=len(idx);hits=int(np.sum(c.canaries[idx]==c.reports[b,idx+lag]))
            p=float(binom.sf(hits-1,n,.5)) if n else 1.
            pp.append(p);nn.append(n)
            zz=float((hits-.5*n)/max(np.sqrt(.25*n),1.))
            z.append(zz)
            chunks.extend((min(n/25.,2.),np.clip(zz/5.,-2,2),min(-np.log10(max(p,1e-20))/8.,3.),hits/max(n,1)))
        counts.append(nn);ps.append(pp);lag_scores.append(z)
        # All features correspond to observations, NOT causal truth.
        row=np.concatenate([rf,prob,np.asarray(chunks,np.float32),
            np.array([(c.probes[:H]>=0).mean(),min(nn)/25.,max(nn)/25.,1-prob[0]],np.float32)])
        assert len(row)==FEAT
        rows.append(row)
    return pairs,np.stack(rows),np.asarray(counts),np.asarray(ps),np.asarray(lag_scores)

def create_data(seed,per_mode,old_model,split):
    """Construct training/dev evidence only, not the third-world test.
    Eval case generation occurs in independent e129_evaluate.py after freeze.
    """
    xs=[];ys=[];nets=[];pvals=[];counts=[];mode_ids=[];ntrue=[]
    rng=np.random.default_rng(seed*3001+(73402 if split=='train' else 99871))
    for mode in DEV.MODES:
        for idx in range(per_mode):
            c=DEV.world(rng,mode)
            pairs,x,n,p,_=extract(c,old_model)
            y=np.array([int(c.parents[b]==a) for a,b in pairs],np.int8)
            xs.append(x);ys.append(y);nets.append((mode,idx));pvals.append(p);counts.append(n)
            mode_ids.extend([mode]*len(pairs));ntrue.append(int(y.sum()))
    return dict(X=np.concatenate(xs),y=np.concatenate(ys),
                ps=np.concatenate(pvals),counts=np.concatenate(counts),
                modes=np.array(mode_ids),per_mode=per_mode,
                networks=len(nets),positives=int(sum(ntrue)))

def choose_threshold(scores,dev,method,limit_null_fp=0,limit_global_neg_rate=.0015):
    """Choose threshold ONLY using E129 development labels, no sealed test data.
    Prefer highest true-edge recall subject to zero false accusations across
    no-copy/broadcast DEV networks and <=0.15% all negative pair assertions.
    A returned value >1 gives an explicitly trivial all-abstain rule, which is
    reported, not concealed.
    """
    s=np.asarray(scores);y=dev['y'];m=dev['modes'];neg=(y==0)
    null=(m=='independent')|(m=='broadcast')
    possible=np.r_[1.0000001,np.unique(s)]
    best=(0,1.0000001,0,0)
    for t in possible:
        pred=s>=t
        fp_null=int((pred&neg&null).sum())
        fp=int((pred&neg).sum());tp=int((pred&(y==1)).sum())
        if fp_null>limit_null_fp or fp>int(limit_global_neg_rate*neg.sum()):continue
        if tp>best[0] or (tp==best[0] and t>best[1]):best=(tp,float(t),fp,fp_null)
    return dict(threshold=best[1],dev_tp=best[0],dev_fp=best[2],dev_null_fp=best[3],
                dev_positives=int(y.sum()),method=method,rule='zero false edges across dev null+leak, <=0.15% negatives')

def apply(scores,threshold):return np.asarray(scores)>=threshold

def train_one(seed,steps=350,train_per=135,dev_per=60):
    torch.set_num_threads(1);torch.manual_seed(seed+129009)
    frozen,oldck=E128.load(seed)
    oldsha=fingerprint(frozen)
    tr=create_data(seed,train_per,frozen,'train');dv=create_data(seed,dev_per,frozen,'dev')
    X=torch.from_numpy(tr['X']);Y=torch.from_numpy(tr['y'].astype(np.float32))
    model=EvidenceGate();initial=fingerprint(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    rng=np.random.default_rng(seed*37+9)
    best=float('inf');best_step=0;params=None;curve=[]
    # Balanced mini-batches avoid trivially predicting all negatives.
    positive=np.flatnonzero(tr['y']==1);negative=np.flatnonzero(tr['y']==0)
    assert len(positive)>100
    for step in range(1,steps+1):
        picks=np.r_[rng.choice(positive,160,replace=True),rng.choice(negative,320,replace=True)]
        rng.shuffle(picks)
        yy=Y[picks];logits=model(X[picks]);loss=F.binary_cross_entropy_with_logits(logits,yy)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%25==0:
            with torch.no_grad():
                pred=model(torch.from_numpy(dv['X']));
                d=float(F.binary_cross_entropy_with_logits(pred,torch.from_numpy(dv['y'].astype(np.float32))).item())
            curve.append([step,round(d,6)])
            if d<best:best=d;best_step=step;params=copy.deepcopy(model.state_dict())
    model.load_state_dict(params);model.eval().requires_grad_(False)
    with torch.no_grad():neural=torch.sigmoid(model(torch.from_numpy(dv['X']))).numpy()
    logit=LogisticRegression(C=1.0,max_iter=700,class_weight='balanced',random_state=seed)
    logit.fit(tr['X'],tr['y'])
    # Statistical input: Bonferroni-adjusted exact binomial p; no training labels.
    e_stats=1-np.minimum(dv['ps'].min(1)*60,1)
    # Scores for baseline and models are all frozen before third world.
    gates={
       'e129_neural':choose_threshold(neural,dv,'E129 trained neural'),
       'logistic_control':choose_threshold(logit.predict_proba(dv['X'])[:,1],dv,'supervised logistic control'),
       'e128_original':{'threshold':.50,'method':'unaltered E128 decision'},
       'exact_binomial':{'threshold':1-.05,'method':'Bonferroni familywise exact randomization'},
       'neural_plus_exact':choose_threshold(neural,dv,'E129 neural + exact gate')}
    # Combined method must pass both E129 learned threshold and a fixed alpha\n    # exact test; the conjunction avoids risk of spurious high neural scores.
    gate={'min_support_n':5,'minimum_neural_proba':gates['e129_neural']['threshold'],
          'maximum_exact_p':.05/(20*3)}
    assert fingerprint(frozen)==oldsha
    checkpoints={
      'seed':seed,'weights':model.state_dict(),'fingerprint':fingerprint(model),'initial_fingerprint':initial,
      'trainable':sum(p.numel() for p in model.parameters()),
      'old_e128_fingerprint':oldsha,'old_e128_sha256':__import__('hashlib').sha256(
          (ROOT/'mentra_e128'/'results'/f'seed_{seed}_intervention.pt').read_bytes()).hexdigest(),
      'steps_requested':steps,'best_step':best_step,'dev_bce':best,
      'supervised_edge_calibration':True,'train_networks':tr['networks'],'dev_networks':dv['networks'],
      'train_copy_edges':tr['positives'],'dev_copy_edges':dv['positives'],
      'thresholds':gates,'hybrid_gate':gate,'curve':curve,
      'logistic_coef':logit.coef_.tolist(),'logistic_intercept':logit.intercept_.tolist(),
      'training_generator_sha256':hashlib.sha256((HERE/'e129_dev_world.py').read_bytes()).hexdigest(),
      'sealed_generator_sha256_before_training':hashlib.sha256((HERE/'e129_sealed_world.py').read_bytes()).hexdigest(),
      'label_method':'ground-truth direct copy edges used for E129 TRAIN/DEV; never inference',
    }
    assert checkpoints['fingerprint']!=initial
    (HERE/'results').mkdir(exist_ok=True)
    torch.save(checkpoints,HERE/'results'/f'seed_{seed}_calibrator.pt')
    print('TRAIN',seed,'new_params',checkpoints['trainable'],'dev',checkpoints['dev_copy_edges'],
          'steps',best_step,'thresholds',[(k,round(v['threshold'],4)) for k,v in gates.items()],flush=True)
    return checkpoints

def load(seed):
    ck=torch.load(HERE/'results'/f'seed_{seed}_calibrator.pt',map_location='cpu',weights_only=True)
    m=EvidenceGate();m.load_state_dict(ck['weights']);m.eval().requires_grad_(False)
    assert fingerprint(m)==ck['fingerprint']
    return m,ck

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--steps',type=int,default=350)
    a=p.parse_args()
    if a.seed:train_one(a.seed,a.steps)
    else:
        for s in SEEDS:train_one(s,a.steps)