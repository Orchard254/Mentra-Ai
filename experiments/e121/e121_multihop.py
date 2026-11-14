"""E121 exploratory: trainable shared-hop neural router on frozen E119 roots and new synthetic nodes.
This file is a research prototype; exact graph traversal only constructs labels/baselines.
"""
import copy, hashlib, json, math, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'mentra_e120'))
from e120_learned_join import parents_for, LearnedJoin, sha_file, TRAIN_ALIASES, DEV_ALIASES, TEST_ALIASES, HOLDOUT_IN_FAMILY, ALIAS_LIST, PARENTS, ALIASES
from e119_relational_transfer import fingerprint

DIM=48
N=12
REL=4
REL_NAMES=('action','part','uses','located_in')

def new_model():
    return SharedHop()

class SharedHop(nn.Module):
    """Shared learned row scorer; explicit differentiable memory iterations supplied by architecture."""
    def __init__(self):
        super().__init__()
        self.scorer=nn.Sequential(nn.Linear(DIM*4+(REL*2+1),64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        self.scale=nn.Parameter(torch.tensor(7.))
    def score(self,q,k,requested,rowrels):
        b,e,d=k.shape
        q2=q[:,None,:].expand(-1,e,-1)
        cs=(q2*k).sum(-1,keepdim=True)
        x=torch.cat([q2,k,torch.abs(q2-k),q2*k,cs,
                     F.one_hot(requested,REL)[:,None,:].expand(-1,e,-1).float(),
                     F.one_hot(rowrels,REL).float()],-1)
        return self.scorer(x).squeeze(-1)*self.scale.clamp(1,18)
    def forward(self,case):
        q=case['query']
        k=case['nodevec'].gather(1,case['src'][:,:,None].expand(-1,-1,DIM))
        val=case['nodevec'].gather(1,case['dst'][:,:,None].expand(-1,-1,DIM))
        last=None
        for step in range(case['depth']):
            row_scores=self.score(q,k,case['request'][:,step],case['rel'])
            weights=row_scores.softmax(-1)
            q=F.normalize((weights[:,:,None]*val).sum(1),dim=-1)
            last=weights
        # Extract answer probability via final row weights, NOT argmax intermediate hard routing.
        final_prob=torch.zeros((q.shape[0],case['nodevec'].shape[1]),device=q.device,dtype=q.dtype).scatter_add(1,case['dst'],last)
        return final_prob,last

def prepare_source(seed):
    """Read frozen E119 and frozen E120 actual checkpoint, leaving their bytes unchanged."""
    torch.set_num_threads(1)
    s=parents_for(seed)
    ck=ROOT/'mentra_e120'/'results'/f'seed_{seed}'/'learned_composer.pt'
    obj=torch.load(ck,weights_only=True,map_location='cpu')
    e120=LearnedJoin();e120.load_state_dict(obj['state_dict'])
    assert fingerprint(e120)==obj['fingerprint']
    e120.eval().requires_grad_(False)
    return s,e120,dict(e119=s['parent_files'],e120=str(sha_file(ck)),e120_fingerprint=fingerprint(e120))

def make_batch(source,aliases,seed,batch_size=64,depth=3,n=N,relseq=None):
    """Fresh graph each example: one E119 parent key + 11 fresh random node keys.
    Every node has one outgoing edge for each of 4 synthetic relation types,
    shuffled among n*4 candidates. Intermediate path not supervised, only final node ID.
    """
    if depth<1 or depth>10: raise ValueError('depth')
    rng=np.random.default_rng(seed)
    aids=rng.integers(0,len(aliases),size=batch_size)
    a=[aliases[i] for i in aids]
    root_key=source['key'][torch.tensor([PARENTS.index(ALIASES[v]) for v in a])]
    query=source['q'][torch.tensor([ALIAS_LIST.index(v) for v in a])]
    other=F.normalize(torch.tensor(rng.standard_normal((batch_size,n-1,DIM)),dtype=torch.float32),dim=-1)
    nodevec=torch.cat([root_key[:,None,:],other],1)
    # each node has exactly four typed edges; nodes 0..n-1 (0 = E119 frozen parent)
    dst=np.stack([rng.integers(0,n,size=(n,REL)) for _ in range(batch_size)]).astype(np.int64)
    # Each example generates a fresh synthetic graph; tables and answer values are shuffled.
    req=np.array(relseq if relseq is not None else rng.integers(0,REL,size=(batch_size,depth)),dtype=np.int64)
    if req.ndim==1:req=np.repeat(req[None,:],batch_size,axis=0)
    assert req.shape==(batch_size,depth)
    answers=[]
    for j in range(batch_size):
        cur=0
        for rel in req[j]:cur=dst[j,cur,int(rel)]
        answers.append(cur)
    src=np.tile(np.repeat(np.arange(n),REL)[None,:],(batch_size,1))
    rel=np.tile(np.tile(np.arange(REL),n)[None,:],(batch_size,1))
    vals=dst.reshape(batch_size,n*REL)
    perm=np.stack([rng.permutation(n*REL) for _ in range(batch_size)])
    src=np.take_along_axis(src,perm,axis=1)
    rel=np.take_along_axis(rel,perm,axis=1)
    vals=np.take_along_axis(vals,perm,axis=1)
    return { 'query':query, 'nodevec':nodevec, 'src':torch.tensor(src),
             'rel':torch.tensor(rel), 'dst':torch.tensor(vals),
             'request':torch.tensor(req), 'target':torch.tensor(answers),
             'depth':depth, 'alias':a }

def loss_fn(p,t):return -torch.log(p[torch.arange(len(t)),t].clamp_min(1e-9)).mean()

def evaluate(model,source,aliases,depth,seed,batches=6,batch_size=64):
    correct=total=0
    for i in range(batches):
        case=make_batch(source,aliases,seed+i*1297,batch_size,depth)
        with torch.no_grad():p,_=model(case)
        correct+=int((p.argmax(-1)==case['target']).sum());total+=len(p)
    return (correct,total)

def train_seed(seed,steps=650,dev_every=50,bs=48):
    torch.set_num_threads(1)
    source,e120,provenance=prepare_source(seed)
    old={key:fingerprint(source[key]) for key in ('memory','type')}
    torch.manual_seed(seed+12100)
    model=SharedHop();initial=fingerprint(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=1e-4)
    best_score=-1;best=None;best_step=0
    rng=np.random.default_rng(seed+121110)
    curve=[]
    for step in range(1,steps+1):
        model.train()
        depth=int(rng.choice((2,3)))
        case=make_batch(source,TRAIN_ALIASES,int(rng.integers(0,2**31-1)),bs,depth)
        p,_=model(case)
        loss=loss_fn(p,case['target'])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%dev_every==0:
            model.eval()
            dev2=evaluate(model,source,DEV_ALIASES,2,seed*351+step,3)
            dev3=evaluate(model,source,DEV_ALIASES,3,seed*411+step,3)
            score=(dev2[0]+dev3[0])/(dev2[1]+dev3[1]);curve.append((step,round(loss.item(),4),round(score,4)))
            if score>best_score:best_score=score;best=copy.deepcopy(model.state_dict());best_step=step
    model.load_state_dict(best);model.eval().requires_grad_(False)
    assert fingerprint(model)!=initial
    assert all(fingerprint(source[k])==old[k] for k in old)
    assert fingerprint(e120)==provenance['e120_fingerprint']
    results={}
    for grp,aliases in [('seen_family',TRAIN_ALIASES),('unseen_alias',HOLDOUT_IN_FAMILY),('unseen_parent',TEST_ALIASES)]:
        for d in (2,3,4,5):
            a,b=evaluate(model,source,aliases,d,seed*10007+len(grp)*300+d*57,6)
            results[f'{grp}_depth{d}']={'correct':a,'total':b}
    # Strong source-only/logic baseline: exact graph traverse always correct on synthetic rows.
    result={'seed':seed,'steps':steps,'new_params':sum(x.numel() for x in model.parameters()),
            'old_e119_fingerprints':old,'frozen_provenance':provenance,'new_fingerprint':fingerprint(model),
            'checkpoint_step':best_step,'development_score':best_score,'curve':curve,'results':results}
    torch.save(dict(state_dict=model.state_dict(),fingerprint=fingerprint(model),seed=seed,steps=steps,provenance=provenance),HERE/'results'/f'seed_{seed}.pt')
    (HERE/'results'/f'seed_{seed}.json').write_text(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    torch.set_num_threads(1)
    vals=[train_seed(s) for s in (1301,1302,1303)]
    (HERE/'results'/'summary.json').write_text(json.dumps({'seeds':vals},indent=2))
    for x in vals:print('seed',x['seed'],'beststep',x['checkpoint_step'],'dev',x['development_score'],'test',x['results']['unseen_parent_depth4'],x['results']['unseen_parent_depth5'],flush=True)