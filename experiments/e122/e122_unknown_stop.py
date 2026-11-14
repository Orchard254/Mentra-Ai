"""E122 research: a *new* learned continue/answer/missing/ambiguous policy.

Reads real frozen E119 & E121 saved weights. E121 supplies frozen row scores.
A hand-coded hop loop, a node-local requested relation, and explicit terminal
markers are still given: this is not autonomous planning or language reasoning.
Gold graph traversal creates labels only, never runs during learned inference.
"""
from __future__ import annotations
import os, sys, copy, json, hashlib, random, math
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent.parent
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'mentra_e121'))
from e121_multihop import SharedHop, prepare_source, TRAIN_ALIASES, DEV_ALIASES, TEST_ALIASES, HOLDOUT_IN_FAMILY, DIM, REL
from e120_learned_join import PARENTS, ALIASES, ALIAS_LIST
from e119_relational_transfer import fingerprint

CONTINUE, ANSWER, MISSING, AMBIGUOUS=range(4)
NAMES=('CONTINUE','ANSWER','MISSING','AMBIGUOUS')
FEATURES=('terminal','best_score','second_score','score_margin','best_cos','second_cos','best_relation_match','second_relation_match','best_probability','second_probability','score_entropy')

@dataclass
class Graph:
    nodevec:torch.Tensor
    root_query:torch.Tensor
    src:torch.Tensor
    rel:torch.Tensor
    dst:torch.Tensor
    node_request:torch.Tensor
    terminal:torch.Tensor
    alias:str

@dataclass
class Gold:
    status:int
    answer:int|None
    steps:int
    trace:list[int]
    mode:str

class StopPolicy(nn.Module):
    """No graph counts or oracle labels as input; classification from frozen scores."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(len(FEATURES),64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,4))
    def forward(self,x):return self.net(x)

def load_frozen(seed):
    torch.set_num_threads(1)
    source,e120,prov=prepare_source(seed)
    file=ROOT/'mentra_e121'/'results'/f'seed_{seed}.pt'
    obj=torch.load(file,weights_only=True,map_location='cpu')
    older=SharedHop();older.load_state_dict(obj['state_dict'])
    assert fingerprint(older)==obj['fingerprint']
    older.eval().requires_grad_(False)
    assert all(not p.requires_grad for m in (source['memory'],source['type'],e120,older) for p in m.parameters())
    ckhash=hashlib.sha256(file.read_bytes()).hexdigest()
    return source,older,{'E119':prov['e119'],'E120':prov['e120'],'E121_sha256':ckhash,'E121_fingerprint':fingerprint(older),'E119_memory_fingerprint':fingerprint(source['memory']),'E119_type_fingerprint':fingerprint(source['type'])}

def new_graph(source,aliases,seed,depth=2,n=12,mode='answer'):
    """Construct a fresh graph with one unique intended root chain of depth edges.

    The graph can terminate at a marked STOP node, have zero matching outgoing
    edges, or two conflicting matching edges. Other nodes have distractor edges.
    Neither the target depth nor gold status is given to neural inference.
    """
    if not (1<=depth<=10 and n>=depth+4 and mode in ('answer','missing','ambiguous')):raise ValueError('invalid graph generation')
    rng=np.random.default_rng(seed)
    alias=aliases[int(rng.integers(len(aliases)))]
    root_idx=PARENTS.index(ALIASES[alias])
    query_idx=ALIAS_LIST.index(alias)
    root_key=source['key'][root_idx].detach().clone()
    vec=torch.cat([root_key[None],F.normalize(torch.tensor(rng.standard_normal((n-1,DIM)),dtype=torch.float32),dim=-1)],0)
    root_query=source['q'][query_idx].detach().clone()
    next_rel=rng.integers(0,REL,size=n,dtype=np.int64)
    stop=np.zeros(n,dtype=np.float32)
    path=[0]+list(rng.choice(np.arange(1,n),size=depth,replace=False))
    # Build unrelated graph edges first; no hidden shortcut/direct gold labels.
    edges=[]
    for node in range(n):
        if node in path:continue
        for r in range(REL):
            if rng.random()<0.60:edges.append((node,r,int(rng.integers(n))))
            if rng.random()<0.06:edges.append((node,r,int(rng.integers(n))))
    # For path nodes make all *other* relation types present as distractors.
    for j,node in enumerate(path):
        r=int(next_rel[node]);
        for other in range(REL):
            if other!=r and rng.random()<0.85:
                edges.append((node,other,int(rng.integers(n))))
        if j<depth:
            edges.append((node,r,path[j+1]))
    node=path[-1];r=int(next_rel[node]);
    if mode=='answer':
        stop[node]=1.0
        # Some terminal nodes contain tempting matching edges: terminal must win.
        if rng.random()<0.55:edges.append((node,r,int(rng.integers(n))))
        if rng.random()<0.18:edges.append((node,r,int(rng.integers(n))))
    elif mode=='ambiguous':
        destinations=rng.choice([x for x in range(n) if x!=node],size=2,replace=False)
        edges.extend([(node,r,int(x)) for x in destinations])
    # missing mode deliberately has zero matching edges at endpoint.
    rng.shuffle(edges)
    src,rel,dst=map(lambda i:torch.tensor([e[i] for e in edges],dtype=torch.long),range(3))
    graph=Graph(vec,root_query,src,rel,dst,torch.from_numpy(next_rel),torch.tensor(stop),alias)
    status={'answer':ANSWER,'missing':MISSING,'ambiguous':AMBIGUOUS}[mode]
    return graph,Gold(status,path[-1] if mode=='answer' else None,depth,path,mode)

def exact_symbolic(graph,max_steps=12):
    """Mandatory exact graph-baseline: no learning. No unbounded traversal."""
    cur=0
    for hop in range(max_steps+1):
        if graph.terminal[cur]>0.5:return ANSWER,cur,hop
        if hop==max_steps:return -1,None,hop
        mask=(graph.src==cur)&(graph.rel==graph.node_request[cur])
        rows=torch.where(mask)[0]
        if len(rows)==0:return MISSING,None,hop
        if len(rows)>1:return AMBIGUOUS,None,hop
        cur=int(graph.dst[int(rows[0])])
    raise AssertionError('unreachable')

@torch.no_grad()
def evidence(graph,cur,old):
    q=graph.root_query if cur==0 else graph.nodevec[cur]
    k=graph.nodevec[graph.src]
    request=graph.node_request[cur].view(1)
    scores=old.score(q.view(1,-1),k.view(1,-1,DIM),request,graph.rel.view(1,-1))[0]
    vals,idx=scores.topk(2)
    order=idx.long()
    sim=(k[order]*q[None,:]).sum(-1)
    rel_match=(graph.rel[order]==request.item()).float()
    probs=scores.softmax(0)
    ent=-(probs*probs.clamp_min(1e-10).log()).sum() / math.log(len(scores))
    f=torch.stack((
       graph.terminal[cur], vals[0]/100,vals[1]/100,(vals[0]-vals[1])/100,
       sim[0],sim[1],rel_match[0],rel_match[1],
       probs[order[0]],probs[order[1]],ent))
    return f,int(order[0]),int(graph.dst[int(order[0])]),dict(top_sim=float(sim[0]),second_sim=float(sim[1]),top_rel=int(graph.rel[int(order[0])]),first=float(vals[0]),second=float(vals[1]))

def teacher_rows(graph,gold,old):
    """The graph oracle creates supervised trace labels, never fed to inference."""
    xs=[];ys=[]
    for cur in gold.trace[:-1]:
        f,_,_,_=evidence(graph,cur,old)
        xs.append(f);ys.append(CONTINUE)
    f,_,_,_=evidence(graph,gold.trace[-1],old)
    xs.append(f);ys.append(gold.status)
    return xs,ys

@torch.no_grad()
def predict(graph,old,policy,max_steps=12):
    """Learner controls STOP / MISSING / AMBIGUOUS; E121 controls row choice.

    No use of gold depth, graph solution, correct row/count or correct target.
    The fixed outer safety limit is not the intended depth.
    """
    cur=0;trail=[]
    for i in range(max_steps+1):
        f,row,nextnode,extra=evidence(graph,cur,old)
        logits=policy(f.view(1,-1))[0]
        status=int(logits.argmax())
        trail.append(dict(node=cur,action=NAMES[status],selected_row=row,probs=[round(float(v),4) for v in logits.softmax(-1)],**extra))
        if status==ANSWER:return dict(status=ANSWER,answer=cur,steps=i,trace=trail)
        if status in (MISSING,AMBIGUOUS):return dict(status=status,answer=None,steps=i,trace=trail)
        if i==max_steps:return dict(status=-1,answer=None,steps=i,trace=trail)
        cur=nextnode
    raise AssertionError('unreachable')

@torch.no_grad()
def fixed_heuristic(graph,old,max_steps=12):
    """Strong hand-coded comparator using the SAME frozen E121 scores.

    It can see node terminal flags and source-vector cosine, but not exact row IDs
    (unlike the perfect symbolic comparator).
    """
    cur=0
    for hop in range(max_steps+1):
        if graph.terminal[cur]>.5:return ANSWER,cur,hop
        if hop==max_steps:return -1,None,hop
        q=graph.root_query if cur==0 else graph.nodevec[cur]
        k=graph.nodevec[graph.src]
        similar=(k*q).sum(-1)
        matching=(similar>.87)&(graph.rel==graph.node_request[cur])
        ix=torch.where(matching)[0]
        if len(ix)==0:return MISSING,None,hop
        if len(ix)>1:return AMBIGUOUS,None,hop
        cur=int(graph.dst[int(ix[0])])
    raise AssertionError('unreachable')

def generate_rows(source,old,aliases,seed,count,depths=(1,2,3),n=12,mode_cycle=('answer','missing','ambiguous')):
    x=[];y=[];mode_count={v:0 for v in mode_cycle}
    for j in range(count):
        mode=mode_cycle[j%len(mode_cycle)]
        depth=depths[(j//len(mode_cycle))%len(depths)]
        g,gold=new_graph(source,aliases,seed+j*479,depth=depth,n=n,mode=mode)
        a,b=teacher_rows(g,gold,old);x.extend(a);y.extend(b);mode_count[mode]+=1
    return torch.stack(x),torch.tensor(y),mode_count

def train_seed(seed,steps=400,examples=900):
    source,old,prov=load_frozen(seed)
    before=(fingerprint(source['memory']),fingerprint(source['type']),fingerprint(old))
    x,y,modes=generate_rows(source,old,TRAIN_ALIASES,seed*333,examples)
    devx,devy,_=generate_rows(source,old,DEV_ALIASES,seed*444,180)
    torch.manual_seed(seed+12200)
    pol=StopPolicy();initial=fingerprint(pol)
    opt=torch.optim.AdamW(pol.parameters(),lr=.005,weight_decay=1e-4)
    w=torch.tensor([.5,2.,2.,2.]) # ensure terminal decisions not swamped by path steps
    best=-1.;best_state=None;beststep=None;curve=[]
    rng=np.random.default_rng(seed*555)
    for step in range(1,steps+1):
        idx=torch.from_numpy(rng.integers(len(y),size=128))
        pred=pol(x[idx]);loss=F.cross_entropy(pred,y[idx],weight=w)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%25==0:
            with torch.no_grad():
                pred=pol(devx).argmax(-1);cm=[int(((pred==c)&(devy==c)).sum())/max(int((devy==c).sum()),1) for c in range(4)]
                # dev macro recall; no heldout score tuning
                acc=float((pred==devy).float().mean());score=sum(cm)/4
            curve.append(dict(step=step,loss=round(float(loss.item()),4),dev_accuracy=round(acc,4),macro_recall=round(score,4)))
            if score>best:best=score;best_state=copy.deepcopy(pol.state_dict());beststep=step
    pol.load_state_dict(best_state);pol.eval().requires_grad_(False)
    assert fingerprint(pol)!=initial
    assert before==(fingerprint(source['memory']),fingerprint(source['type']),fingerprint(old))
    path=HERE/'results'/f'seed_{seed}_stop.pt'
    torch.save(dict(state_dict=pol.state_dict(),fingerprint=fingerprint(pol),parent=prov,train_word_aliases=TRAIN_ALIASES,steps=steps,checkpoint_step=beststep),path)
    return source,old,pol,dict(seed=seed,params=sum(p.numel() for p in pol.parameters()),fingerprint=fingerprint(pol),parent=prov,train_episodes=examples,train_step_labels={NAMES[c]:int((y==c).sum()) for c in range(4)},checkpoint_step=beststep,dev_macro=best,curve=curve)

def evaluate_cases(source,old,pol,aliases,seed,depths,n=12,per_mode=120,store_failures=12):
    results={};errors=[]
    for mode in ('answer','missing','ambiguous'):
        good_status=good_answer=good_all=changed=0
        heur=syml=0
        total=per_mode*len(depths)
        for di,d in enumerate(depths):
            for j in range(per_mode):
                g,gold=new_graph(source,aliases,seed+di*100000+j*547+('answer','missing','ambiguous').index(mode)*10000000,depth=d,n=n,mode=mode)
                pred=predict(g,old,pol)
                ok_status=pred['status']==gold.status
                ok_answer=(gold.status!=ANSWER or pred['answer']==gold.answer)
                correct=ok_status and ok_answer
                good_status+=ok_status;good_answer+=ok_answer;good_all+=correct
                hs,ha,_=fixed_heuristic(g,old);ss,sa,_=exact_symbolic(g)
                heur+=int(hs==gold.status and (gold.status!=ANSWER or ha==gold.answer))
                syml+=int(ss==gold.status and (gold.status!=ANSWER or sa==gold.answer))
                if not correct and len(errors)<store_failures:
                    errors.append(dict(mode=mode,depth=d,alias=g.alias,expected_status=NAMES[gold.status],got_status=NAMES[pred['status']] if pred['status']>=0 else 'LIMIT',expected_node=gold.answer,got_node=pred['answer'],trace=pred['trace'][:4]))
        results[mode]=dict(correct=good_all,total=total,status_correct=good_status,answer_compatible=good_answer,heuristic_correct=heur,symbolic_correct=syml)
    return results,errors

def run_all():
    torch.set_num_threads(1)
    runs=[]
    for seed in (1301,1302,1303):
        print('Training',seed,flush=True)
        source,old,pol,rec=train_seed(seed)
        tests={};fails={}
        for name,aliases,d,n,per_mode in [
            ('unseen_alias_1to3',HOLDOUT_IN_FAMILY,(1,2,3),12,40),
            ('unseen_parent_4to6',TEST_ALIASES,(4,5,6),12,40),
            ('unseen_parent_7to9',TEST_ALIASES,(7,8,9),24,30),
            ('unseen_parent_48nodes_4to8',TEST_ALIASES,(4,6,8),48,30)]:
            out,err=evaluate_cases(source,old,pol,aliases,seed*9000+len(name),d,n,per_mode)
            tests[name]=out;fails[name]=err
            a=sum(v['correct'] for v in out.values());t=sum(v['total'] for v in out.values())
            print(' ',name,a,'/',t,'heuristic',sum(v['heuristic_correct'] for v in out.values()),'symbolic',sum(v['symbolic_correct'] for v in out.values()),flush=True)
        rec['heldout']=tests;rec['failures']=fails
        (HERE/'results'/f'seed_{seed}.json').write_text(json.dumps(rec,indent=2,default=lambda v: v.item() if isinstance(v,np.generic) else str(v)))
        runs.append(rec)
    summary=dict(experiment='E122_learned_unknown_hop_stop_missing_ambiguity',status_names=NAMES,features=FEATURES,protocol=dict(train_depths=[1,2,3],all_earlier_parameters_frozen=True,source_root='E119',frozen_row_scorer='E121',teacher_graph_traversal_only_for_labels=True,programmed_outer_loop=True,explicit_terminal_marker=True),runs=runs)
    (HERE/'results'/'summary.json').write_text(json.dumps(summary,indent=2,default=lambda v: v.item() if isinstance(v,np.generic) else str(v)))
    return summary

if __name__=='__main__':
    print('E122 starting',flush=True)
    run_all()