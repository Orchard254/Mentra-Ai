"""E129 calibration world (NOT the sealed third evaluation world).
Adds weak probes, shared shocks, subtle delay, and ordinary null histories to the
training/development curriculum. Copying labels used for CALIBRATION only.
"""
import numpy as np
from e128_intervention import World
MODES=('high_probe','low_probe','drift','common_shock','twohop','independent','broadcast')

def world(rng,mode='low_probe',T=240):
    n=5;assert mode in MODES
    truth=rng.integers(0,2,T,dtype=np.int8)
    for t in range(1,T):
        if rng.random()<.42:truth[t]=truth[t-1]
    p0=rng.uniform(.40,.95,n)
    quality=np.broadcast_to(p0[:,None],(n,T)).copy()
    if mode=='drift':quality=np.clip(p0[:,None]+rng.normal(0,.025,(n,T)).cumsum(1),.20,.97)
    natural=np.where(rng.random((n,T))<quality,truth,1-truth).astype(np.int8)
    shocks=rng.random(T)<(.18 if mode in ('common_shock','independent','broadcast') else .07)
    for t in range(1,T):
        if shocks[t-1] and rng.random()<.62:shocks[t]=True
    natural[:,shocks]=1-truth[shocks]
    parent=np.full(n,-1,np.int8);lag=np.zeros(n,np.int8)
    for b in range(2,n):
        if mode not in ('independent','broadcast') and rng.random()<.73:
            parent[b]=int(rng.choice(np.arange(b) if mode=='twohop' else [0,1]))
            lag[b]=int(rng.integers(0,3))
    density=.82 if mode=='high_probe' else (.18 if mode=='independent' else .30)
    probes=np.where(rng.random(T)<density,rng.integers(n,size=T),-1).astype(np.int8)
    bits=rng.integers(0,2,T,dtype=np.int8)
    report=np.empty_like(natural);leaks=np.full(T,-1,np.int8)
    channels={}
    if mode=='broadcast':
        for t in np.where(probes>=0)[0]:
            if rng.random()<.70:
                receiver=int(rng.choice([b for b in range(n) if b!=probes[t]]))
                at=min(T-1,t+int(rng.integers(0,3)))
                channels.setdefault(at,[]).append((receiver,int(bits[t])));leaks[t]=receiver
    fidelity=rng.uniform(.68,.97,n)
    for t in range(T):
        for b in range(n):
            x=int(natural[b,t]);a=int(parent[b]);tt=t-int(lag[b])
            if a>=0 and tt>=0 and rng.random()<fidelity[b]:x=int(report[a,tt])
            if probes[t]==b:x=int(bits[t])
            report[b,t]=x
        for b,value in channels.get(t,[]):report[b,t]=value
    perm=rng.permutation(n);inv=np.argsort(perm)
    pars=np.array([int(inv[parent[k]]) if parent[k]>=0 else -1 for k in perm],np.int8)
    pp=np.array([int(inv[x]) if x>=0 else -1 for x in probes],np.int8)
    ll=np.array([int(inv[x]) if x>=0 else -1 for x in leaks],np.int8)
    return World(report[perm],truth,pp,bits,pars,lag[perm],ll,mode)