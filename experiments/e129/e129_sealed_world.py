"""E129 third, untouched stress world: distinct time-series mechanism and probe schedule.
Author-created prospectively BEFORE E129 calibration is trained. Not an independent
external or real-world benchmark. No model/threshold tuning permitted on its labels.
"""
import numpy as np
from e128_intervention import World
MODES=('clear','sparse','drifting','shocks','twohop','no_copy','leak','near_unobservable')

def world(rng,mode='sparse',T=260):
    assert mode in MODES and T==260
    n=5
    # Persistent truth with rare changes, not the E128 IID-with-short-runs truth.
    truth=np.empty(T,np.int8);truth[0]=rng.integers(0,2)
    for t in range(1,T):truth[t]=truth[t-1] if rng.random()<.77 else 1-truth[t-1]
    strength=rng.uniform(.42,.93,size=n)
    walk=rng.normal(0,.032 if mode=='drifting' else .010,size=(n,T))
    qual=np.clip(strength[:,None]+np.cumsum(walk,axis=1),.16,.98)
    shocks=np.zeros(T,bool);t=0
    while t<T:
        if rng.random() < (.12 if mode in ('shocks','no_copy','leak','near_unobservable') else .04):
            duration=int(rng.integers(2,11));shocks[t:min(T,t+duration)]=True;t+=duration
        else:t+=1
    natural=np.where(rng.random((n,T))<qual,truth[None,:],1-truth[None,:]).astype(np.int8)
    for t in np.where(shocks)[0]:
        if rng.random()<.85:natural[:,t]=1-truth[t]
    order=rng.permutation(n)
    par=np.full(n,-1,np.int8);lags=np.zeros(n,np.int8)
    none=mode in ('no_copy','leak','near_unobservable')
    if not none:
        for rank in range(2,n):
            b=int(order[rank])
            if rng.random() < (.82 if mode=='clear' else .75):
                options=order[:rank] if mode=='twohop' else order[:2]
                par[b]=int(rng.choice(options))
                lags[b]=int(rng.integers(0,3))
    fidelity=rng.uniform(.72,.97,size=n)
    density={'clear':.74,'sparse':.28,'drifting':.36,'shocks':.31,'twohop':.34,'no_copy':.25,'leak':.28,'near_unobservable':.08}[mode]
    probes=np.where(rng.random(T)<density,rng.integers(0,n,size=T),-1).astype(np.int8)
    bits=rng.integers(0,2,T,dtype=np.int8)
    reports=np.empty((n,T),np.int8);leaks=np.full(T,-1,np.int8)
    # Baseline naturally generated before any probe; source is injected at its own
    # timestamp and may be copied by its descendants; shared broadcast leak is
    # explicitly NOT considered a source-to-source copying edge.
    schedule={}
    if mode=='leak':
        for t in np.where(probes>=0)[0]:
            if rng.random()<.64:
                dest=int(rng.choice([j for j in range(n) if j!=probes[t]]))
                delay=int(rng.choice([0,1,2]));tt=t+delay
                if tt<T:
                    schedule.setdefault(tt,[]).append((dest,int(bits[t])));leaks[t]=dest
    for t in range(T):
        for b in order:
            b=int(b);v=int(natural[b,t])
            a=int(par[b]);lag=int(lags[b]);tt=t-lag
            if a>=0 and tt>=0 and rng.random()<fidelity[b]:v=int(reports[a,tt])
            if probes[t]==b:v=int(bits[t])
            reports[b,t]=v
        for dest,v in schedule.get(t,[]):reports[dest,t]=v
    # Permute anonymous source IDs for input; groups stay hidden for evaluation.
    permutation=rng.permutation(n);inverse=np.argsort(permutation)
    parents=np.array([int(inverse[par[k]]) if par[k]>=0 else -1 for k in permutation],dtype=np.int8)
    probes=np.array([int(inverse[k]) if k>=0 else -1 for k in probes],dtype=np.int8)
    leaks=np.array([int(inverse[k]) if k>=0 else -1 for k in leaks],dtype=np.int8)
    return World(reports[permutation],truth,probes,bits,parents,lags[permutation],leaks,mode)

if __name__=='__main__':
    for i,mode in enumerate(MODES):
        c=world(np.random.default_rng(7733+i),mode)
        print(mode,int((c.parents>=0).sum()),int((c.probes>=0).sum()))