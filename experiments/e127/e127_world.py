"""E127 independently written reporting-network generator.
Causal labels/parent/roots and current correct answers are NEVER features.
Unobserved copy delays, reliability drift and shared independent shocks.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'mentra_e125'),str(ROOT/'mentra_e126'),str(ROOT/'mentra_e124')]
from e125_hidden_copies import Network

SCENARIOS={
  'clean_new':dict(delays=(0,),fidelity=(.93,.99),drift=0.,shock=.04),
  'delayed':dict(delays=(1,2),fidelity=(.86,.98),drift=.00,shock=.04),
  'drifting':dict(delays=(0,1,2),fidelity=(.85,.98),drift=.75,shock=.07),
  'common_shock':dict(delays=(0,1,2),fidelity=(.82,.96),drift=.15,shock=.32),
  'combined':dict(delays=(0,1,2),fidelity=(.75,.96),drift=.85,shock=.23),
  'counterfactual_no_copy':dict(delays=(0,1,2),fidelity=(.85,.97),drift=.7,shock=.35,copy_rate=0.),
}

def generate(rng:np.random.Generator,mode='combined',n=5,H=80):
    cfg=SCENARIOS[mode]
    n=int(n); H=int(H);T=H+1
    # temporal truth is not perfectly IID: bursts of similar answers, yet not constant
    truth=rng.integers(0,2,size=T).astype(np.int8)
    same=rng.random(T)<.22
    for t in range(1,T):
        if same[t]: truth[t]=truth[t-1]
    shock=np.zeros(T,dtype=np.bool_)
    t=0
    while t<T:
        if rng.random()<cfg['shock']:
            duration=min(T-t,int(rng.integers(1,4)))
            shock[t:t+duration]=True
            t+=duration
        else:t+=1
    arr=np.zeros((n,T),np.int8)
    roots=np.arange(n,dtype=np.int32)
    parents=np.full(n,-1,dtype=np.int32)
    delays=np.zeros(n,dtype=np.int32)
    original_p=np.zeros(n,dtype=np.float32)
    copy_rate=cfg.get('copy_rate',.43)
    change_at=int(rng.integers(max(9,H//3),max(10,2*H//3)))
    for a in range(n):
        base=float(rng.uniform(.51,.94)) if rng.random()<.85 else float(rng.uniform(.27,.50))
        if rng.random()<cfg['drift']:
            # errors can change markedly and even reverse reliability.
            alternate=float(rng.uniform(.28,.49)) if base>.51 else float(rng.uniform(.72,.94))
        else:alternate=base
        original_p[a]=base
        solo=np.zeros(T,dtype=np.int8)
        for t in range(T):
            p=base if t<change_at else alternate
            value=truth[t] if rng.random()<p else 1-truth[t]
            if shock[t]: value=1-truth[t]
            solo[t]=value
        if a and rng.random()<copy_rate:
            source=int(rng.integers(0,a))
            parents[a]=source
            roots[a]=roots[source]
            lag=int(rng.choice(cfg['delays']))
            delays[a]=lag
            fidelity=float(rng.uniform(*cfg['fidelity']))
            for t in range(T):
                if t>=lag and rng.random()<fidelity:arr[a,t]=arr[source,t-lag]
                else:arr[a,t]=solo[t]
        else:arr[a]=solo
    net=Network(historical=arr[:,:H].copy(),verified=truth[:H].copy(),
                current=arr[:,H].copy(),gold=int(truth[H]),roots=roots,
                source_p=original_p,parents=parents)
    # metadata is separate, not read by models
    return net,dict(delays=delays.tolist(),shock_rate=float(shock.mean()),change_at=change_at)

def networks(seed,count,mode='combined',n=5,H=80):
    rng=np.random.default_rng(seed)
    return [generate(rng,mode,n,H)[0] for _ in range(count)]

if __name__=='__main__':
    for mode in SCENARIOS:
        x=networks(82,500,mode)
        pairs=sum(np.any(z.roots[:,None]==z.roots[None,:]) for z in x)
        print(mode,len(x),'copy_networks',sum(len(set(z.roots))<len(z.roots) for z in x),'truth_bal',np.mean([z.gold for z in x]))