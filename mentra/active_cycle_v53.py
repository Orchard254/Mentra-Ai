"""Development-only V53: parity-graph cycle-cover query planner.

Plan extra same/different questions from graph topology, never answer bits.
Single corrupted verifier answers become contradictory cycles and are refused.
This is DETECTION, not V52's automatic repair; no multi-error guarantee.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict, deque

class CyclePlanError(ValueError):
    pass

class _DSU:
    def __init__(self):
        self.parent={}
    def find(self,x):
        if x not in self.parent:self.parent[x]=x
        root=x
        while self.parent[root]!=root:root=self.parent[root]
        while self.parent[x]!=x:
            nxt=self.parent[x];self.parent[x]=root;x=nxt
        return root
    def union(self,x,y):
        a,b=self.find(x),self.find(y)
        if a!=b:self.parent[max(a,b)]=min(a,b)

@dataclass(frozen=True)
class CycleQueryPlan:
    queries: tuple[tuple[tuple[int,...],tuple[int,...],int], ...]
    initial_verifier_bits: int
    bridge_indices: tuple[int,...]
    cycle_indices: tuple[int,...]
    original_claim_repeats: int
    extra_verifier_bits_required: int
    bridges_by_channel: tuple[int,...]

def _validate_row(x):
    if isinstance(x,(str,bytes)):raise CyclePlanError('BAD_TOKEN_ROW')
    try:r=tuple(x)
    except (ValueError,TypeError) as exc:raise CyclePlanError('BAD_TOKEN_ROW') from exc
    if len(r)!=12 or len(set(r))!=12 or any(type(k) is not int or not 0<=k<64 for k in r):
        raise CyclePlanError('BAD_TOKEN_ROW')
    return r

def _validate_action(b,a,c,j):
    b,a,c=map(_validate_row,(b,a,c))
    if type(j) is not int or j not in range(4):raise CyclePlanError('BAD_ACTION_ID')
    if b!=c:raise CyclePlanError('NOT_AN_INVOLUTION')
    if set(b)!=set(a):raise CyclePlanError('CHANGED_VOCAB')
    changes=[k for k in range(12) if b[k]!=a[k]]
    if len(changes)!=2 or a[changes[0]]!=b[changes[1]] or a[changes[1]]!=b[changes[0]]:
        raise CyclePlanError('NOT_SINGLE_SWAP')
    return b,a

def _find_bridges(adjacency):
    """Iterative Tarjan with edge IDs; parallel edges are not bridges."""
    tin,low,parent,parent_edge={}, {}, {}, {}
    clock=0; bridges=set()
    for start in sorted(adjacency):
        if start in tin:continue
        parent[start]=None
        stack=[(start,0)]
        tin[start]=low[start]=clock;clock+=1
        while stack:
            u,i=stack[-1]
            if i<len(adjacency[u]):
                v,e=adjacency[u][i]
                stack[-1]=(u,i+1)
                if e==parent_edge.get(u):continue
                if v in tin:
                    low[u]=min(low[u],tin[v])
                else:
                    parent[v],parent_edge[v]=u,e
                    tin[v]=low[v]=clock;clock+=1
                    stack.append((v,0))
            else:
                stack.pop()
                p=parent[u]
                if p is not None:
                    low[p]=min(low[p],low[u])
                    if low[u]>tin[p]:bridges.add(parent_edge[u])
    return bridges

def _tree_path_edges(adjacency,src,dst):
    todo=deque([src]);from_node={src:None};from_edge={}
    while todo and dst not in from_node:
        u=todo.popleft()
        for v,e in adjacency[u]:
            if v not in from_node:
                from_node[v]=u;from_edge[v]=e;todo.append(v)
    if dst not in from_node:raise AssertionError('CHALLENGE_ACROSS_SEPARATE_TREES')
    out=set();at=dst
    while at!=src:
        out.add(from_edge[at]);at=from_node[at]
    return out

def plan_cycle_queries(transitions,feedback):
    """Cover every verifier bridge by a cycle, querying existing TRAIN endpoints.

    Each tree's DFS-ordered leaves are paired across a half-turn. Every bridge
    lies on a chosen path. Repeats of original edge signatures are counted.
    """
    if not isinstance(transitions,(list,tuple)) or not isinstance(feedback,(list,tuple)) or not transitions or not feedback:
        raise CyclePlanError('INVALID_OR_EMPTY_POOLS')
    action_dsu=_DSU()
    for rec in transitions:
        if not isinstance(rec,(list,tuple)) or len(rec)!=4:raise CyclePlanError('BAD_ACTION_RECORD')
        b,a=_validate_action(*rec)
        action_dsu.union(b,a)
    valid=[]
    for rec in feedback:
        if not isinstance(rec,(list,tuple)) or len(rec)!=4:raise CyclePlanError('BAD_FEEDBACK_RECORD')
        x,y=_validate_row(rec[0]),_validate_row(rec[1]);j,b=rec[2:]
        if type(j) is not int or j not in range(4) or type(b) is not int or b not in (0,1):
            raise CyclePlanError('BAD_FEEDBACK_TYPES')
        valid.append((x,y,j,b))
    queries=[];all_bridge=set();bridge_counts=[]
    for channel in range(4):
        selected=[(i,x,y) for i,(x,y,j,_) in enumerate(valid) if j==channel]
        adj=defaultdict(list);contracted=[]
        for i,x,y in selected:
            u,v=action_dsu.find(x),action_dsu.find(y)
            contracted.append((i,x,y,u,v))
            adj[u].append((v,i));adj[v].append((u,i))
        bridges=_find_bridges(adj)
        all_bridge.update(bridges);bridge_counts.append(len(bridges))
        comp=_DSU()
        for i,x,y,u,v in contracted:
            comp.find(u);comp.find(v)
            if i not in bridges:comp.union(u,v)
        forest=defaultdict(list);leaf_endpoint={}
        for i,x,y,u,v in contracted:
            if i not in bridges:continue
            a,b=comp.find(u),comp.find(v)
            if a==b:raise AssertionError('BRIDGE_CONTRACTED')
            forest[a].append((b,i));forest[b].append((a,i))
            leaf_endpoint[(a,i)]=x;leaf_endpoint[(b,i)]=y
        for a in forest:forest[a].sort()
        seen=set()
        for start in sorted(forest):
            if start in seen:continue
            leaves=[];tree_edges=set();stack=[start]
            while stack:
                u=stack.pop()
                if u in seen:continue
                seen.add(u)
                for v,e in forest[u]:tree_edges.add(e)
                if len(forest[u])==1:leaves.append(u)
                stack.extend(v for v,_ in reversed(forest[u]) if v not in seen)
            if len(leaves)<2:raise AssertionError('NONTRIVIAL_TREE_WITHOUT_LEAVES')
            ordered=[];walk=[(start,None)]
            while walk:
                u,p=walk.pop()
                if len(forest[u])==1:ordered.append(u)
                for v,e in reversed(forest[u]):
                    if v!=p:walk.append((v,u))
            if len(ordered)!=len(leaves):raise AssertionError('LEAF_DFS_MISMATCH')
            half=(len(ordered)+1)//2
            covered=set()
            for k in range(half):
                a=ordered[k];b=ordered[(k+half)%len(ordered)]
                xa=leaf_endpoint[(a,forest[a][0][1])]
                xb=leaf_endpoint[(b,forest[b][0][1])]
                if xa==xb:raise AssertionError('SAME_ENDPOINT_QUERY')
                queries.append((xa,xb,channel))
                covered|=_tree_path_edges(forest,a,b)
            if covered!=tree_edges:raise AssertionError('BRIDGE_NOT_COVERED')
    signatures={(min(x,y),max(x,y),j) for x,y,j,_ in valid}
    duplicates=sum((min(x,y),max(x,y),j) in signatures for x,y,j in queries)
    return CycleQueryPlan(tuple(queries),len(valid),tuple(sorted(all_bridge)),
                          tuple(i for i in range(len(valid)) if i not in all_bridge),
                          duplicates,len(queries),tuple(bridge_counts))

def cycle_verified_discover(transitions,feedback,additional_feedback):
    """Refuse any signed inconsistency; simulator must pay for new verifier bits."""
    from .discovered_binding_v51 import discover, UnsupportedGrammar
    from .verifier_graph_v47 import ContradictoryFeedback
    plan=plan_cycle_queries(transitions,feedback)
    if not isinstance(additional_feedback,(list,tuple)) or len(additional_feedback)!=len(plan.queries):
        raise CyclePlanError('MISSING_OR_EXTRA_PAID_QUERIES')
    combined=list(feedback)
    for expected,answer in zip(plan.queries,additional_feedback):
        if not isinstance(answer,(list,tuple)) or len(answer)!=4:
            raise CyclePlanError('BAD_CHALLENGE_RECORD')
        if type(answer[2]) is not int or (tuple(answer[0]),tuple(answer[1]),answer[2])!=expected or type(answer[3]) is not int or answer[3] not in (0,1):
            raise CyclePlanError('WRONG_OR_MALFORMED_CHALLENGE')
        combined.append(tuple(answer))
    try:
        parser=discover(transitions,tuple(combined),require_full_budget=False)
    except (ContradictoryFeedback,UnsupportedGrammar) as exc:
        raise CyclePlanError('CONTRADICTORY_OR_UNIDENTIFIABLE_EVIDENCE') from exc
    return parser, {'initial_verifier_bits':len(feedback),
                    'additional_paid_verifier_bits':len(additional_feedback),
                    'total_paid_verifier_bits':len(combined),
                    'bridge_count':len(plan.bridge_indices),
                    'repeated_original_claims':plan.original_claim_repeats,
                    'error_policy':'detect-and-refuse; no automatic correction'}
