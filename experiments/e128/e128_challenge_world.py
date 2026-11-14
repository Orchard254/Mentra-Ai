"""E128 additional independently coded out-of-generator stress world.
Authored AFTER inspecting the primary E128 synthetic results; hence post-hoc,
not an externally sealed or independently authored benchmark.
Different mechanism: Markov truth, drifting random-walk reliability, sparse
random probe schedule, longer global misinformation episodes, transitive copies.
"""
from __future__ import annotations
import numpy as np
from e128_intervention import World
CONDITIONS=('sparse_probes','mixed_lags','smooth_drift','long_common_shocks',
            'two_hop','no_copy','broadcast_contamination')

def challenge(rng:np.random.Generator,condition='mixed_lags',T=240):
    assert condition in CONDITIONS
    n=5
    y=np.zeros(T,dtype=np.int8)
    y[0]=int(rng.integers(2))
    for t in range(1,T):y[t]=(y[t-1] if rng.random()<.38 else 1-y[t-1])
    baseline=np.zeros((n,T),dtype=np.int8)
    p0=rng.uniform(.53,.89,size=n)
    if condition=='smooth_drift':
        p_walk=np.clip(p0[:,None]+np.cumsum(rng.normal(0,.035,size=(n,T)),axis=1),.20,.97)
    else:p_walk=np.broadcast_to(p0[:,None],(n,T))
    for z in range(n):
        baseline[z]=np.where(rng.random(T)<p_walk[z],y,1-y)
    shock_chance=.16 if condition in ('long_common_shocks','two_hop','broadcast_contamination') else .06
    shock=np.zeros(T,bool)
    for t in range(T):
        if (t>0 and shock[t-1] and rng.random()<.70) or rng.random()<shock_chance:
            shock[t]=True
    baseline[:,shock]=1-y[shock]
    par=np.full(n,-1,dtype=np.int8)
    lag=np.zeros(n,dtype=np.int8)
    if condition not in ('no_copy','broadcast_contamination'):
        for z in range(2,n):
            if rng.random()<.75:
                # TRANSITIVE condition has possible parent that is a copier.
                parent_choices=np.arange(z) if condition=='two_hop' else np.arange(2)
                par[z]=int(rng.choice(parent_choices))
                lag[z]=int(rng.choice([0,1,2])) if condition!='sparse_probes' else 0
    # Sparser randomized canaries than training: 45% events vs 90%,
    # and no per-source balancing. The randomized bit remains independent of y.
    probes=np.full(T,-1,dtype=np.int8)
    values=rng.integers(0,2,size=T,dtype=np.int8)
    active=rng.random(T)<.45
    probes[active]=rng.integers(0,n,size=active.sum()).astype(np.int8)
    reports=baseline.copy();leaks=np.full(T,-1,dtype=np.int8)
    # 74-95% links, lower than in training under some conditions.
    fidel=np.array([float(rng.uniform(.74,.95)) for _ in range(n)])
    burst=[]
    if condition=='broadcast_contamination':
        for t in np.where(probes>=0)[0]:
            if rng.random()<.77:
                k=int(rng.integers(0,3));b=int(rng.choice([i for i in range(n) if i!=probes[t]]))
                if t+k<T:burst.append((t+k,b,int(values[t]),int(t)))
    bytime={}
    for k,b,v,t in burst:bytime.setdefault(k,[]).append((b,v,t))
    for t in range(T):
        for z in range(n):
            if par[z]>=0:
                src=int(par[z]);back=t-int(lag[z]);
                if back>=0 and rng.random()<fidel[z]:reports[z,t]=reports[src,back]
            if probes[t]==z:reports[z,t]=values[t]
        for b,v,origin_t in bytime.get(t,[]):
            reports[b,t]=v;leaks[origin_t]=b
    perm=rng.permutation(n);inv=np.argsort(perm)
    newpar=np.array([int(inv[par[x]]) if par[x]>=0 else -1 for x in perm],dtype=np.int8)
    newprobe=np.array([int(inv[p]) if p>=0 else -1 for p in probes],dtype=np.int8)
    newleak=np.array([int(inv[p]) if p>=0 else -1 for p in leaks],dtype=np.int8)
    return World(reports[perm],y,newprobe,values,newpar,lag[perm],newleak,condition)

if __name__=='__main__':
    rng=np.random.default_rng(120)
    for mode in CONDITIONS:
        x=challenge(rng,mode)
        print(mode,x.reports.shape,'true edges',int((x.parents>=0).sum()),'probes',int((x.probes>=0).sum()))