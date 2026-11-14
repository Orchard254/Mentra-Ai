"""E123 research: evidence-guided termination WITHOUT a terminal marker.

The frozen E121 row scorer supplies link scores. A newly learned policy must
CONTINUE, ANSWER, say INSUFFICIENT, or say CONFLICT from local evidence.

IMPORTANT: synthetic oracle thresholds and a structured witness format are
engineered. No natural-language semantics or unsupervised logic is claimed.
The correct graph/path/labels are NEVER input to inference.
"""
from __future__ import annotations
import copy, hashlib, json, math, sys
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'mentra_e122'))
from e122_unknown_stop import (load_frozen, new_graph, evidence, CONTINUE, ANSWER,
     MISSING as INSUFFICIENT, AMBIGUOUS as CONFLICT, NAMES as OLDNAMES)
sys.path.insert(0,str(ROOT/'mentra_e119'))
from e119_relational_transfer import fingerprint
from e121_multihop import TRAIN_ALIASES, DEV_ALIASES, TEST_ALIASES, HOLDOUT_IN_FAMILY
NAMES=('CONTINUE','ANSWER','INSUFFICIENT','CONFLICT')
MODES=('answer','missing','edge_conflict','witness_conflict','duplicate','weak','early_answer')
FEATURE_NAMES=('best_score','second_score','score_margin','best_cos','second_cos','best_rel_match',
 'second_rel_match','best_probability','second_probability','score_entropy',
 'witness_top_conf','witness_bottom_conf','witness_conf_gap',
 'witness_value_agree','witness_source_independent','witness_conf_product','row_total_log')
THRESHOLD=.70

@dataclass
class EvidenceGraph:
    graph:object
    values:torch.Tensor
    confidence:torch.Tensor
    sources:torch.Tensor
    mode:str
    requested_depth:int

class EvidencePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(len(FEATURE_NAMES),64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,4))
    def forward(self,x):return self.net(x)

def param_count(m):return sum(x.numel() for x in m.parameters())

def make_case(source,aliases,seed,depth=3,n=12,mode='answer',near_boundary=False):
    """New graph, no terminal flag; binary witness values carry stop evidence.

    For ANSWER: two independent sources agree with high confidence. For
    CONFLICT: independent high-confidence sources disagree, or two legitimate
    matching graph edges compete. Repeated same-source evidence does NOT count.
    INSUFFICIENT occurs if there is no defensible answer or traversable link.
    """
    if mode not in MODES:raise ValueError(mode)
    rng=np.random.default_rng(seed)
    base='answer' if mode in ('answer','witness_conflict','early_answer') else ('ambiguous' if mode=='edge_conflict' else 'missing')
    graph,gold=new_graph(source,aliases,seed+7919,depth=depth,n=n,mode=base)
    graph.terminal.zero_()  # CRITICAL: there is NO explicit gold end flag anywhere.
    values=torch.tensor(rng.integers(0,1000,size=(n,2)),dtype=torch.long)
    c=torch.tensor(rng.uniform(.01,.52,size=(n,2)),dtype=torch.float32)
    src=torch.tensor(rng.integers(0,50,size=(n,2)),dtype=torch.long)
    end=gold.trace[-2] if mode=='early_answer' else gold.trace[-1]
    def confident():return float(rng.uniform(.665,.84) if near_boundary else rng.uniform(.76,.99))
    if mode in ('answer','witness_conflict','early_answer','duplicate','weak'):
        a=int(rng.integers(0,1000));values[end,0]=a
        values[end,1]= a if mode!='witness_conflict' else (a+int(rng.integers(1,1000)))%1000
        c[end,0]=confident()
        c[end,1]=float(rng.uniform(.40,.699)) if mode=='weak' else confident()
        src[end,0]=int(rng.integers(0,50))
        src[end,1]=src[end,0] if mode=='duplicate' else (src[end,0]+int(rng.integers(1,50)))%50
    # Independent source IDs, witness labels and confidence are observational,
    # not a "goal end" marker. Low-quality distractor claims exist at ALL nodes.
    return EvidenceGraph(graph,values,c,src,mode,depth)

def witness_status(case,node):
    vals=case.values[node];cs=case.confidence[node];sources=case.sources[node]
    if min(float(cs[0]),float(cs[1]))<THRESHOLD or sources[0]==sources[1]:return None
    if vals[0]==vals[1]:return ANSWER
    return CONFLICT

def exact_oracle(case,max_hops=12):
    """Reference task semantics; labels for train/eval only, never in neural inference."""
    g=case.graph;cur=0;trace=[]
    for step in range(max_hops+1):
        w=witness_status(case,cur)
        if w is not None:
            trace.append((cur,w))
            return dict(status=w,answer=int(case.values[cur,0]) if w==ANSWER else None,node=cur,hops=step,trace=trace)
        if step==max_hops:return dict(status=-1,answer=None,node=cur,hops=step,trace=trace)
        rows=torch.where((g.src==cur)&(g.rel==g.node_request[cur]))[0]
        destinations=set(int(g.dst[int(i)]) for i in rows)
        if len(destinations)!=1:
            s=INSUFFICIENT if len(destinations)==0 else CONFLICT
            trace.append((cur,s));return dict(status=s,answer=None,node=cur,hops=step,trace=trace)
        trace.append((cur,CONTINUE));cur=destinations.pop()
    raise AssertionError('unreachable')

@torch.no_grad()
def features(case,node,old):
    g=case.graph
    e,row,nextnode,details=evidence(g,node,old)
    # E122's first feature is its explicit terminal marker; DROP that feature.
    vals=e[1:];conf=case.confidence[node]
    order=torch.argsort(conf,descending=True);top,bot=conf[order]
    claim=torch.stack((top,bot,top-bot,
        (case.values[node,0]==case.values[node,1]).float(),
        (case.sources[node,0]!=case.sources[node,1]).float(),
        top*bot,torch.tensor(math.log1p(len(g.src))/6)))
    feature=torch.cat((vals,claim))
    assert len(feature)==len(FEATURE_NAMES)
    return feature,nextnode,dict(best_row=row,top_cos=float(e[4]),second_cos=float(e[5]),best_rel=float(e[6]),second_rel=float(e[7]))

@torch.no_grad()
def predict(case,old,policy,max_hops=12,return_trace=False):
    """No terminal flag, teacher trace, case mode, gold label, or true hop count."""
    cur=0;history=[]
    for h in range(max_hops+1):
        f,proposed,details=features(case,cur,old)
        logits=policy(f[None])[0];action=int(logits.argmax())
        if return_trace:history.append(dict(node=cur,decision=NAMES[action],p=[round(float(x),4) for x in logits.softmax(-1)],**details))
        if action==ANSWER:return dict(status=ANSWER,answer=int(case.values[cur,0]),node=cur,hops=h,trace=history)
        if action in (INSUFFICIENT,CONFLICT):return dict(status=action,answer=None,node=cur,hops=h,trace=history)
        if h==max_hops:return dict(status=-1,answer=None,node=cur,hops=h,trace=history)
        cur=proposed
    raise AssertionError('unreachable')

@torch.no_grad()
def naive_single_witness(case,old,max_hops=12):
    """Intentionally weak nonneural comparison: accept one strong claim."""
    g=case.graph;cur=0
    for h in range(max_hops+1):
        if float(case.confidence[cur].max())>.70:
            return dict(status=ANSWER,answer=int(case.values[cur,int(case.confidence[cur].argmax())]),node=cur,hops=h)
        _,n,_=features(case,cur,old)
        if h==max_hops:return dict(status=-1,answer=None,node=cur,hops=h)
        cur=n
    raise AssertionError('unreachable')

@torch.no_grad()
def handcrafted_on_features(case,old,max_hops=12):
    """Simple threshold baseline (no access to exact graph src/rel IDs)."""
    cur=0
    for h in range(max_hops+1):
        f,nextnode,_=features(case,cur,old)
        # Match trained model's *observable* witness and E121 similarity inputs.
        if f[10]>=THRESHOLD and f[11]>=THRESHOLD and f[14]>.5:
            action=ANSWER if f[13]>.5 else CONFLICT
            return dict(status=action,answer=int(case.values[cur,0]) if action==ANSWER else None,node=cur,hops=h)
        # top2 E121 row evidence; only consider a row when relation matches.
        valid1=(f[3]>.87 and f[5]>.5)
        valid2=(f[4]>.87 and f[6]>.5)
        if not valid1:return dict(status=INSUFFICIENT,answer=None,node=cur,hops=h)
        if valid2:return dict(status=CONFLICT,answer=None,node=cur,hops=h)
        if h==max_hops:return dict(status=-1,answer=None,node=cur,hops=h)
        cur=nextnode
    raise AssertionError('unreachable')

def correct(result,gold):
    return (result['status']==gold['status'] and result['node']==gold['node']
            and (gold['status']!=ANSWER or result['answer']==gold['answer']))

def make_features(source,old,aliases,seed,count,depths=(1,2,3),n=12,near_boundary=False):
    x=[];y=[];cases=[];outcome={}
    for i in range(count):
        mode=MODES[i%len(MODES)];dep=depths[(i//len(MODES))%len(depths)]
        c=make_case(source,aliases,seed+i*137,dep,n,mode,near_boundary)
        oracle=exact_oracle(c)
        if oracle['status']<0:continue
        for node,action in oracle['trace']:
            f,_,_=features(c,node,old);x.append(f);y.append(action)
        cases.append(c);outcome[mode]=outcome.get(mode,0)+1
    return torch.stack(x),torch.tensor(y,dtype=torch.long),cases,outcome

def train(seed,steps=400,episodes=840):
    torch.set_num_threads(1)
    source,old,prov=load_frozen(seed)
    old_hashes={k:fingerprint(source[k]) for k in ('memory','type')}
    old_hashes['e121']=fingerprint(old)
    X,y,_,modes=make_features(source,old,TRAIN_ALIASES,seed*1567,episodes)
    DX,DY,_,_=make_features(source,old,DEV_ALIASES,seed*2143,210)
    torch.manual_seed(seed+12300)
    net=EvidencePolicy();initial=fingerprint(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=1e-4)
    rng=np.random.default_rng(seed+4137);w=torch.tensor([.6,1.7,1.7,1.7])
    best=-1.;best_state=None;best_step=0;curve=[]
    for step in range(1,steps+1):
        ids=torch.tensor(rng.integers(0,len(X),size=160))
        net.train();loss=F.cross_entropy(net(X[ids]),y[ids],weight=w)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%25==0:
            net.eval()
            with torch.no_grad():
                pred=net(DX).argmax(-1)
                recall=[float(((pred==k)&(DY==k)).sum())/max(int((DY==k).sum()),1) for k in range(4)]
                score=sum(recall)/4
            curve.append(dict(step=step,loss=round(float(loss.detach()),5),dev_macro=round(score,5)))
            if score>best:best=score;best_state=copy.deepcopy(net.state_dict());best_step=step
    net.load_state_dict(best_state);net.eval().requires_grad_(False)
    assert fingerprint(net)!=initial
    assert {k:fingerprint(source[k]) for k in ('memory','type')} | {'e121':fingerprint(old)}==old_hashes
    obj=dict(seed=seed,params=param_count(net),fingerprint=fingerprint(net),frozen_fingerprints=old_hashes,parent=prov,
             steps=steps,best_step=best_step,dev_macro=best,train_episode_types=modes,
             train_step_count=len(y),train_step_labels={NAMES[k]:int((y==k).sum()) for k in range(4)},curve=curve)
    torch.save(dict(state_dict=net.state_dict(),fingerprint=fingerprint(net),seed=seed,parent=prov,best_step=best_step),HERE/'results'/f'seed_{seed}.pt')
    return source,old,net,obj

def eval_group(source,old,net,aliases,seed,depths,n,per_mode=24,near_boundary=False,samples=10):
    aggregate={m:dict(correct=0,total=0,heuristic=0,oracle=0,naive=0) for m in MODES}
    failure=[];kinds={}
    for mode_id,mode in enumerate(MODES):
        for dep in depths:
            for i in range(per_mode):
                case=make_case(source,aliases,seed+mode_id*1000000+dep*10723+i*811,dep,n,mode,near_boundary)
                gold=exact_oracle(case);pred=predict(case,old,net,return_trace=len(failure)<samples)
                h=handcrafted_on_features(case,old)
                naive=naive_single_witness(case,old)
                entry=aggregate[mode];entry['correct']+=int(correct(pred,gold));entry['total']+=1
                entry['heuristic']+=int(correct(h,gold));entry['oracle']+=int(correct(gold,gold));entry['naive']+=int(correct(naive,gold))
                if not correct(pred,gold) and len(failure)<samples:
                    failure.append(dict(mode=mode,depth=dep,alias=case.graph.alias,
                        expected=NAMES[gold['status']] if gold['status']>=0 else 'LIMIT',got=NAMES[pred['status']] if pred['status']>=0 else 'LIMIT',
                        expected_node=gold['node'],got_node=pred['node'],expected_answer=gold['answer'],got_answer=pred['answer'],trace=pred['trace'][:8]))
    return aggregate,failure

def counterfactual_tests(source,old,net,seed,count=80):
    """Explicitly manipulate observed evidence, not program labels, at fixed nodes."""
    rng=np.random.default_rng(seed*519);outcome={name:dict(correct=0,total=0) for name in ('answer_relabel','answer_to_conflict','collapse_sources','lower_confidence','delete_link','add_conflicting_link')}
    examples=[]
    for i in range(count):
        depth=int(rng.integers(2,6));case=make_case(source,TEST_ALIASES,seed*1543+i*719,depth,24,'answer')
        # original answer should be answerable, and make manipulations on copied data.
        from copy import deepcopy
        for name in outcome:
            x=deepcopy(case);g=x.graph;end=exact_oracle(x)['node']
            if name=='answer_relabel':
                value=int((int(x.values[end,0])+417)%1000);x.values[end,:]=value
            elif name=='answer_to_conflict':x.values[end,1]=(x.values[end,0]+1)%1000
            elif name=='collapse_sources':x.sources[end,1]=x.sources[end,0]
            elif name=='lower_confidence':x.confidence[end,1]=.25
            elif name=='delete_link':
                # remove the first exact route edge; must stop with INSUFFICIENT at root.
                mask=(g.src==0)&(g.rel==g.node_request[0]);g.src=g.src[~mask];g.rel=g.rel[~mask];g.dst=g.dst[~mask]
            elif name=='add_conflicting_link':
                g.src=torch.cat([g.src,torch.tensor([0])]);g.rel=torch.cat([g.rel,g.node_request[0:1]]);g.dst=torch.cat([g.dst,torch.tensor([int((int(g.dst[0])+1)%len(g.nodevec))])]);
            gold=exact_oracle(x);pred=predict(x,old,net)
            if gold['status']<0:continue
            outcome[name]['correct']+=int(correct(pred,gold));outcome[name]['total']+=1
            if len(examples)<12:examples.append(dict(name=name,expected=NAMES[gold['status']],got=NAMES[pred['status']] if pred['status']>=0 else 'LIMIT',expected_answer=gold['answer'],got_answer=pred['answer']))
    return outcome,examples

def run_all():
    runs=[]
    for seed in (1301,1302,1303):
        print('E123 train seed',seed,flush=True)
        source,old,net,rec=train(seed)
        sets=[('new_alias_short',HOLDOUT_IN_FAMILY,(1,2,3),12,24,False),
              ('new_parent_long',TEST_ALIASES,(4,5,6),24,24,False),
              ('large_graph_long',TEST_ALIASES,(7,9,10),48,18,False),
              ('near_threshold',TEST_ALIASES,(4,6,8),48,18,True)]
        rec['test']={};rec['failures']={}
        for name,aliases,depths,n,k,border in sets:
            vals,fail=eval_group(source,old,net,aliases,seed*30013+len(name),depths,n,k,border)
            rec['test'][name]=vals;rec['failures'][name]=fail
            c=sum(v['correct'] for v in vals.values());t=sum(v['total'] for v in vals.values());h=sum(v['heuristic'] for v in vals.values())
            print(' ',name,c,'/',t,'heuristic',h,flush=True)
        rec['counterfactual'],rec['counterfactual_examples']=counterfactual_tests(source,old,net,seed)
        (HERE/'results'/f'seed_{seed}.json').write_text(json.dumps(rec,indent=2))
        runs.append(rec)
    summary={'experiment':'E123_no_explicit_terminal_noisy_conflicting_witnesses','frozen_parents':True,
             'independent_witness_semantics':True,'engineered_observable_features':FEATURE_NAMES,
             'modes':MODES,'seed_results':runs,'limitations':['synthetic structured evidence','witness reliability cutoff provided to teacher','outer loop programmed','symbolic oracle is exact','E121 match weights frozen','E106 surrogate lineage, no authentic E105 checkpoint']}
    (HERE/'results'/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':run_all()