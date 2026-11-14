"""E120: train a read-only neural two-hop relation composer on E119's frozen heads.

A query is (alias, requested relation). Frozen E119 learns alias->parent and
parent->(part/action) facts. E120 receives a bag of parent/relation/value rows,
not the correct row or path. Only the final value token supervises E120.
The neural model must bind the matching parent and relation. No graph join is
used during neural inference. Plain symbolic join is the mandatory baseline.
This is synthetic graph rewiring over **already learned** E119 vocabulary,
not semantic discovery, new world facts, or an official Academy checkpoint.
"""
from __future__ import annotations
import copy, hashlib, json, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'mentra_e119'))
from e119_composition import (PARENTS, ALIASES, ALIAS_LIST, TypeLinkLearner)
from e119_relational_transfer import (RelationshipMemory, ENTITIES, EIDX,
                                      RIDX, VALUES, fingerprint, SEEDS)

# Parent identities are never in the composer's training QUERY for the latter
# five parents; all may appear as distractor rows. Split is fixed in code.
TRAIN_PARENTS=tuple(PARENTS[:8]); DEV_PARENTS=tuple(PARENTS[8:10]); TEST_PARENTS=tuple(PARENTS[10:])
assert len(TRAIN_PARENTS)==8 and len(DEV_PARENTS)==2 and len(TEST_PARENTS)==3
TRAIN_ALIASES=tuple(a for a in ALIAS_LIST if ALIASES[a] in TRAIN_PARENTS)
DEV_ALIASES=tuple(a for a in ALIAS_LIST if ALIASES[a] in DEV_PARENTS)
TEST_ALIASES=tuple(a for a in ALIAS_LIST if ALIASES[a] in TEST_PARENTS)
# In-family heldout alias IDs are likewise never used for training the new rule.
HOLDOUT_IN_FAMILY=tuple(next(a for a in ALIAS_LIST if ALIASES[a]==p) for p in TRAIN_PARENTS)
TRAIN_ALIASES=tuple(a for a in TRAIN_ALIASES if a not in HOLDOUT_IN_FAMILY)
RELATIONS=('action','part')
NVAL=len(VALUES)
PARENT_ENTITY_IDS=torch.tensor([EIDX[p] for p in PARENTS],dtype=torch.long)
N_ROWS=2*len(PARENTS)
ROW_PARENT=torch.tensor([i for i in range(len(PARENTS)) for _ in RELATIONS],dtype=torch.long)
ROW_REL=torch.tensor([j for _ in PARENTS for j in range(2)],dtype=torch.long)


def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parents_for(seed):
    path=ROOT/'mentra_e119'/'results'/f'seed_{seed}'
    state_files=(path/'relationship_memory.pt',path/'type_links.pt')
    files_hash={str(p.relative_to(ROOT)):sha_file(p) for p in state_files}
    cm,ct=(torch.load(x,weights_only=True,map_location='cpu') for x in state_files)
    mem=RelationshipMemory();mem.load_state_dict(cm['state_dict'])
    typ=TypeLinkLearner();typ.load_state_dict(ct['state_dict'])
    assert fingerprint(mem)==cm['fingerprint']
    assert fingerprint(typ)==ct['fingerprint']
    mem.eval().requires_grad_(False);typ.eval().requires_grad_(False)
    with torch.no_grad():
        alias_probs=typ(torch.arange(len(ALIAS_LIST))).softmax(-1)
        alias_preds=alias_probs.argmax(-1)
        embeddings=mem.entities(PARENT_ENTITY_IDS)
        # E119's frozen relation head supplies the values on both types of edges.
        ent=PARENT_ENTITY_IDS[ROW_PARENT]
        relation=ROW_REL
        row_value=mem(ent,relation).argmax(-1)
    assert all(PARENTS[int(ix)]==ALIASES[a] for a,ix in zip(ALIAS_LIST,alias_preds))
    query_embedding=F.normalize(alias_probs @ embeddings,dim=-1)
    key_embedding=F.normalize(embeddings,dim=-1)
    assert all(not x.requires_grad for m in (mem,typ) for x in m.parameters())
    return dict(memory=mem,type=typ,parent_files=files_hash,
                parent_fingerprints=dict(memory=fingerprint(mem),type=fingerprint(typ)),
                q=query_embedding.detach(),key=key_embedding.detach(),values=row_value.detach())


class LearnedJoin(nn.Module):
    """Trainable row scorer; no equality or relation join executed in forward.

    The inductive bias uses shared vector comparisons (difference/product).
    This is *not* discovery from raw text or from an unconstrained architecture.
    """
    def __init__(self,width=48):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width*4+4,80),nn.GELU(),
                               nn.Linear(80,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,q,req,key,row_rel):
        # q [B,48], key [B,K,48], req [B], row_rel [B,K]
        b,k,w=key.shape
        q=q[:,None,:].expand(-1,k,-1)
        x=torch.cat((q,key,(q-key).abs(),q*key,
                    F.one_hot(req.long(),2)[:,None,:].expand(-1,k,-1).float(),
                    F.one_hot(row_rel.long(),2).float()),-1)
        return self.net(x).squeeze(-1)


def output_probabilities(model,query,rel,key,row_rel,value):
    row_logits=model(query,rel,key,row_rel)
    weights=row_logits.softmax(-1)
    probs=weights.new_zeros((len(query),NVAL))
    return probs.scatter_add(1,value,weights),row_logits


def make_batch(source,aliases,rand,batch_size=64,nrows=10,rewire=1.0,forced_aliases=None,forced_req=None):
    """Synthetic *counterfactual* graph tables sampled from E119 predictions.

    Distinct from real-world observations. Gold last-hop VALUES are computed in
    data construction, never passed to model inference. No index supervision.
    """
    if nrows<2 or nrows>N_ROWS:raise ValueError('bad row count')
    if forced_aliases is not None:
        assert len(forced_aliases)==batch_size
        aids=torch.tensor([ALIAS_LIST.index(a) for a in forced_aliases],dtype=torch.long)
    else:
        aids=torch.tensor([ALIAS_LIST.index(aliases[int(i)]) for i in rand.integers(0,len(aliases),size=batch_size)])
    req=(torch.tensor(forced_req,dtype=torch.long) if forced_req is not None
         else torch.tensor(rand.integers(0,2,size=batch_size),dtype=torch.long))
    # The *correct* target row is determined only for preparing teaching labels.
    predicted_parent=source['q'][aids] @ source['key'].T
    # Using frozen parent model's distribution rather than a manually supplied
    # parent ID: its highest-scoring frozen key is the parent this task queries.
    # E119's saved type-head probabilities are already identity-accurate.
    parent=predicted_parent.argmax(-1)
    choices=[];pos=[]
    for k,r in zip(parent.tolist(),req.tolist()):
        matching_row=2*k+r
        other_same=2*k+(1-r)
        pool=[j for j in range(N_ROWS) if j not in (matching_row,other_same)]
        drawn=rand.choice(pool,size=nrows-2,replace=False).tolist()
        rows=np.array([matching_row,other_same]+drawn,dtype=np.int64)
        rand.shuffle(rows)
        choices.append(rows)
        pos.append(int(np.flatnonzero(rows==matching_row)[0]))
    rows=torch.as_tensor(np.stack(choices),dtype=torch.long)
    value=source['values'][rows].clone()
    # Swap the *values*, not the keys; many training queries now contradict
    # original facts. This prevents memorizing fixed parent->part/verb outputs.
    if rewire:
        for i in range(batch_size):
            if rand.random()<rewire:
                value[i]=value[i,torch.tensor(rand.permutation(nrows),dtype=torch.long)]
    answer=value[torch.arange(batch_size),torch.tensor(pos)]
    return dict(q=source['q'][aids],req=req,
                key=source['key'][ROW_PARENT[rows]],
                row_rel=ROW_REL[rows],value=value,answer=answer,
                correct_rows=torch.tensor(pos),aliases=[ALIAS_LIST[int(a)] for a in aids])


def score_batch(model,batch):
    with torch.no_grad():
        prob,rows=output_probabilities(model,batch['q'],batch['req'],batch['key'],batch['row_rel'],batch['value'])
        pred=prob.argmax(-1)
        chosen_row=rows.argmax(-1)
        right=int((pred==batch['answer']).sum())
        row_right=int((chosen_row==batch['correct_rows']).sum())
    return dict(correct=right,total=len(pred),row_correct=row_right,
                row_total=len(pred))


def baseline_nearest(batch):
    # Optimistically matches parent-key similarity, but cannot distinguish
    # PART from ACTION for the same parent; an ordinary cosine baseline.
    score=(batch['q'][:,None,:]*batch['key']).sum(-1)
    ix=score.argmax(-1)
    guess=batch['value'][torch.arange(len(ix)),ix]
    return int((guess==batch['answer']).sum())


def symbolic_join(batch):
    # Strong explicitly-coded graph join. Provided ONLY as baseline.
    q=batch['q'];keys=batch['key'];req=batch['req'];rels=batch['row_rel']
    cosine=(q[:,None,:]*keys).sum(-1)
    cosine=cosine.masked_fill(rels!=req[:,None],-1e10)
    ix=cosine.argmax(-1)
    guess=batch['value'][torch.arange(len(ix)),ix]
    return int((guess==batch['answer']).sum())


def test_cases(seed,parent_seed,source,model,aliases,nrows,repeats=10,rewire=True):
    rng=np.random.default_rng(seed)
    n=len(aliases)*repeats*2
    # Arrange balanced requests for both relation types while testing every
    # alias, rather than rely on random sampling that may omit an alias.
    cases=[];requests=[]
    for a in aliases:
        for _ in range(repeats):
            cases.extend([a,a]);requests.extend([0,1])
    # Build batches; test all groups also evaluate the exact same cases for controls.
    totals=dict(correct=0,total=0,row_correct=0,row_total=0,nearest=0,symbolic=0)
    failures=[]
    for start in range(0,len(cases),64):
        labels=cases[start:start+64]
        b=make_batch(source,labels,rng,len(labels),nrows,1.0 if rewire else 0,
                     forced_aliases=labels,forced_req=requests[start:start+64])
        # Exactly one test for each alias/relation per repeat; heldout alias
        # identities and parent families were excluded from composer training.
        m=score_batch(model,b)
        for k in ('correct','total','row_correct','row_total'):totals[k]+=m[k]
        totals['nearest']+=baseline_nearest(b);totals['symbolic']+=symbolic_join(b)
        if len(failures)<12:
            with torch.no_grad():pp,rr=output_probabilities(model,b['q'],b['req'],b['key'],b['row_rel'],b['value']);chosen=pp.argmax(-1)
            for i in (chosen!=b['answer']).nonzero().view(-1).tolist():
                if len(failures)>=12:break
                failures.append(dict(alias=b['aliases'][i],requested=RELATIONS[int(b['req'][i])],
                                     expected=VALUES[int(b['answer'][i])],predicted=VALUES[int(chosen[i])],
                                     nrows=nrows,rewired=rewire))
    return dict(**totals,failures=failures,aliases=tuple(aliases),table_rows=nrows,rewired=rewire)


def train_seed(seed,steps=650,batch_size=64):
    torch.set_num_threads(1)
    torch.manual_seed(seed+12000)
    source=parents_for(seed)
    model=LearnedJoin()
    initial=fingerprint(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.0005)
    rng=np.random.default_rng(120000+seed)
    best_loss=float('inf');best_state=None;best_step=None
    # DEV on parent groups completely absent from neural training query.
    dev=make_batch(source,DEV_ALIASES,np.random.default_rng(120010+seed),batch_size=192,nrows=18,rewire=1.)
    for step in range(1,steps+1):
        model.train()
        nrows=(6,10,16)[(step//13)%3]
        b=make_batch(source,TRAIN_ALIASES,rng,batch_size,nrows=nrows,rewire=1.)
        p,_=output_probabilities(model,b['q'],b['req'],b['key'],b['row_rel'],b['value'])
        loss=-torch.log(p[torch.arange(batch_size),b['answer']].clamp_min(1e-9)).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%25==0:
            model.eval()
            with torch.no_grad():
                prob,_=output_probabilities(model,dev['q'],dev['req'],dev['key'],dev['row_rel'],dev['value'])
                vl=-torch.log(prob[torch.arange(len(dev['answer'])),dev['answer']].clamp_min(1e-9)).mean().item()
            if vl<best_loss:
                best_loss=vl;best_state=copy.deepcopy(model.state_dict());best_step=step
    model.load_state_dict(best_state);model.eval().requires_grad_(False)
    assert fingerprint(model)!=initial
    results={
        'train_families_original':test_cases(601+seed,seed,source,model,TRAIN_ALIASES,26,repeats=12,rewire=False),
        'train_families_rewired':test_cases(602+seed,seed,source,model,TRAIN_ALIASES,26,repeats=12,rewire=True),
        'heldout_alias_rewired':test_cases(603+seed,seed,source,model,HOLDOUT_IN_FAMILY,26,repeats=20,rewire=True),
        'heldout_parent_original':test_cases(604+seed,seed,source,model,TEST_ALIASES,26,repeats=20,rewire=False),
        'heldout_parent_rewired':test_cases(605+seed,seed,source,model,TEST_ALIASES,26,repeats=20,rewire=True),
    }
    assert all(fingerprint(x)==source['parent_fingerprints'][k] for k,x in (('memory',source['memory']),('type',source['type'])))
    assert all(sha_file(ROOT/k)==v for k,v in source['parent_files'].items())
    path=HERE/'results'/f'seed_{seed}';path.mkdir(parents=True,exist_ok=True)
    ck=dict(experiment='E120_FROZEN_PARENT_LEARNED_RELATION_COMPOSITION',seed=seed,
            state_dict=model.state_dict(),fingerprint=fingerprint(model),
            old_fingerprints=source['parent_fingerprints'],old_files=source['parent_files'],
            train_aliases=TRAIN_ALIASES,dev_aliases=DEV_ALIASES,heldout_aliases=HOLDOUT_IN_FAMILY,
            heldout_parent_aliases=TEST_ALIASES)
    torch.save(ck,path/'learned_composer.pt')
    reload=torch.load(path/'learned_composer.pt',weights_only=True)
    restored=LearnedJoin();restored.load_state_dict(reload['state_dict'])
    assert fingerprint(restored)==ck['fingerprint']
    out=dict(seed=seed,steps=steps,selected_step=best_step,dev_loss=best_loss,
             old_weights_unchanged=True,old_fingerprints=source['parent_fingerprints'],
             parent_files_unchanged=source['parent_files'],new_params=sum(p.numel() for p in model.parameters()),
             train_aliases=TRAIN_ALIASES,heldout_aliases=HOLDOUT_IN_FAMILY,
             dev_aliases=DEV_ALIASES,heldout_parent_aliases=TEST_ALIASES,
             groups=results,head_fingerprint=ck['fingerprint'])
    (path/'report.json').write_text(json.dumps(out,indent=2))
    return out


def run(steps=650):
    out={str(seed):train_seed(seed,steps) for seed in SEEDS}
    keys=list(out[str(SEEDS[0])]['groups'])
    agg={k:{m:sum(out[str(s)]['groups'][k][m] for s in SEEDS) for m in ('correct','total','row_correct','row_total','nearest','symbolic')} for k in keys}
    summary=dict(experiment='E120_LEARNED_ASSOCIATIVE_COMPOSITION_RESEARCH_ONLY',
                 parents_train=TRAIN_PARENTS,parents_dev=DEV_PARENTS,parents_test=TEST_PARENTS,
                 heldout_aliases=HOLDOUT_IN_FAMILY,head_params=out[str(SEEDS[0])]['new_params'],
                 aggregate=agg,seeds={str(s):dict(head_fingerprint=out[str(s)]['head_fingerprint'],
                     selected_step=out[str(s)]['selected_step'],group_scores={k:out[str(s)]['groups'][k]['correct'] for k in keys}) for s in SEEDS},
                 limitations='Supervised synthetic table rewiring; two relationship types are structured inputs; paired/difference matching features provided. Fixed E119 parent and value vocab. A symbolic join is exact. Aliases heldout from composer, not from predecessor E119. Unblinded locally authored tests. Original E105 checkpoint absent.')
    (HERE/'results'/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary['aggregate'],indent=2),flush=True)
    return summary

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=650)
    args=p.parse_args();run(args.steps)