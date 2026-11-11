"""V50 development: context-dependent factor-to-token-pair binding.

The 12-token observation is a permutation of four key tokens followed by a
permutation of four payload pairs. Every observation has exactly the same
12-token bag. Key token position j states which PHYSICAL payload pair holds
semantic factor j. Action identity and verifier bit are the only supervision
for neural factor learning; hidden factor bits are used to make simulations
and for separate scoring ONLY. The pair codebook and key grammar are engineered.
"""
from __future__ import annotations
from collections import defaultdict
from itertools import permutations, combinations
from dataclasses import dataclass
import random, math, time
import torch
from torch import nn
from torch.nn import functional as F
from .native_verifier_feedback_v46 import DEV_SEEDS
from .verifier_graph_v47 import GraphAnchor, ParityUnionFind, ContradictoryFeedback, UnidentifiableGraph, graph_anchor_loss
from .relational_reader_v49 import PAIR_CODES, _source_parts, ALL_CODES

KEY_CODES = (20,21,22,23)
ALL_BAG = tuple(range(8,16))+KEY_CODES
GENERATOR_VERSION = 'V50_CONTEXT_BINDING_V1'


def split_orders():
    v=list(permutations(range(4)))
    random.Random('MENTRA_V50_KEY_PERMUTATIONS_V1').shuffle(v)
    return {'train':tuple(v[:12]), 'test':tuple(v[12:])}


def layout_orders():
    v=list(permutations(range(4)))
    random.Random('MENTRA_V50_PAYLOAD_PERMUTATIONS_V1').shuffle(v)
    return {'train':tuple(v[:12]), 'test':tuple(v[12:])}


def encode_observation(raw, seed, part='train'):
    if type(seed) is not int or seed not in DEV_SEEDS or part not in ('train','test'):
        raise ValueError('ONLY_PREEXISTING_DEVELOPMENT_SEEDS')
    factors,agent,patient = _source_parts(raw)
    key_choices=split_orders()[part]
    payload_choices=layout_orders()[part]
    key=key_choices[random.Random(f'MENTRA_V50_KEY|{seed}|{agent}|{patient}|{part}').randrange(12)]
    layout=payload_choices[random.Random(f'MENTRA_V50_LAYOUT|{seed}|{patient}|{agent}|{part}').randrange(12)]
    # The key is the ONLY signal assigning each factor to a physical token pair.
    physical=[0]*4
    for semantic,physical_id in enumerate(key):physical[physical_id]=factors[semantic]
    payload=[]
    for physical_id in layout:
        a,b=PAIR_CODES[physical_id]
        payload.extend((b,a) if physical[physical_id] else (a,b))
    row=tuple(KEY_CODES[i] for i in key)+tuple(payload)
    assert len(row)==12 and tuple(sorted(row))==tuple(sorted(ALL_BAG))
    return row


def _row(raw):
    if not isinstance(raw,(tuple,list)) or len(raw)!=12 or any(type(x) is not int for x in raw):
        raise ValueError('INVALID_CONTEXT_TOKENS')
    if tuple(sorted(raw))!=tuple(sorted(ALL_BAG)):
        raise ValueError('BAD_CONTEXT_MULTISET')
    if set(raw[:4])!=set(KEY_CODES) or set(raw[4:])!=set(ALL_CODES):
        raise ValueError('KEY_PAYLOAD_CONTAMINATION')
    return tuple(raw)


def _tensor(x):
    if not isinstance(x,torch.Tensor) or x.dtype!=torch.long or x.ndim!=2 or x.shape[1]!=12:
        raise ValueError('INVALID_CONTEXT_TENSOR')
    for row in x.tolist():_row(row)


def teacher_pools(transitions,feedback,seed):
    if len(transitions)!=512 or len(feedback)!=512:raise ValueError('UNMATCHED_V46_PAID_FEEDBACK')
    t=tuple((encode_observation(b,seed),encode_observation(a,seed),encode_observation(c,seed),j)
            for b,a,c,j in transitions)
    f=tuple((encode_observation(a,seed),encode_observation(b,seed),j,eq)
            for a,b,j,eq in feedback)
    if not all(b==c and b!=a and set(b[:4])==set(KEY_CODES) and b[:4]==a[:4] for b,a,c,j in t):
        raise AssertionError('ACTION_CONTEXT_NOT_STABLE')
    return t,f


def infer_anchors(transitions, feedback, min_anchor_size=8):
    if len(transitions)!=512 or len(feedback)!=512:raise ValueError('UNMATCHED_V46_PAID_FEEDBACK')
    uf=[ParityUnionFind() for _ in range(4)]
    for b,a,c,j in transitions:
        b,a,c=_row(b),_row(a),_row(c)
        if c!=b or j not in range(4):raise ValueError('NONINVOLUTION_OR_BAD_ACTION')
        for f in range(4):uf[f].connect(b,a,int(f==j))
    for a,b,j,equal in feedback:
        a,b=_row(a),_row(b)
        if j not in range(4) or equal not in (0,1):raise ValueError('BAD_VERIFIER')
        uf[j].connect(a,b,1-equal)
    import hashlib,json
    anchors=[]
    for f,g in enumerate(uf):
        groups=defaultdict(list)
        for token in sorted(g.parent):
            root,parity=g.find(token);groups[root].append((token,parity))
        ranked=sorted(groups.values(),key=lambda group:(-len(group),min(v for v,_ in group)))
        if not ranked or len(ranked[0])<min_anchor_size:raise UnidentifiableGraph('WEAK_COMPONENT')
        main=ranked[0];baseline=dict(main)[min(z for z,_ in main)]
        points=tuple(sorted((row,bit^baseline) for row,bit in main))
        h=hashlib.sha256(json.dumps(points,separators=(',',':')).encode()).hexdigest()
        anchors.append(GraphAnchor(f,points,len(points),len(ranked),len(g.parent),g.edges,len(g.parent)-len(points),h))
    return tuple(anchors)


def orientations(x):
    """Researcher-engineered physical token-pair order features (NOT unsupervised)."""
    _tensor(x)
    positions=torch.stack([torch.stack([(x==a).long().argmax(1),(x==b).long().argmax(1)],1)
                           for a,b in PAIR_CODES],dim=1)
    return torch.where(positions[:,:,0]<positions[:,:,1],-torch.ones_like(positions[:,:,0],dtype=torch.float),
                       torch.ones_like(positions[:,:,0],dtype=torch.float))


class BagControl(nn.Module):
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed+5001)
        self.embedding=nn.Embedding(32,4);self.bias=nn.Parameter(torch.zeros(4))
    def forward(self,x):
        _tensor(x)
        return (self.embedding(x.sort(1).values).sum(1)/math.sqrt(12)+self.bias).tanh()


class StaticPairControl(nn.Module):
    """V49-capacity token-pair decoder that cannot inspect the context key."""
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed+5002)
        self.table=nn.Parameter(torch.zeros(4,8,8));self.bias=nn.Parameter(torch.zeros(4))
        self.register_buffer('ii',torch.tensor([i for i,j in combinations(range(8),2)]))
        self.register_buffer('jj',torch.tensor([j for i,j in combinations(range(8),2)]))
    def forward(self,x):
        _tensor(x);tail=x[:,4:]-8
        a=tail[:,self.ii];b=tail[:,self.jj]
        signal=(self.table[:,a,b]-self.table[:,b,a]).sum(-1).T/14
        return (signal+self.bias).tanh()


class KeyBindingReader(nn.Module):
    """Learn key-token to physical-pair binding via graph feedback, no bit labels.

    The physical-pair orientation extractor is explicitly engineered. The 4x4
    key matching matrix is fitted from actions and verifier comparisons. This
    reader is intentionally an inductive-bias upper bound, not general language.
    """
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed+5003)
        self.match=nn.Parameter(torch.zeros(4,4))  # key token -> physical pair
        self.gain=nn.Parameter(torch.randn(4)*.25)
        self.bias=nn.Parameter(torch.zeros(4))
    def forward(self,x):
        _tensor(x)
        key=x[:,:4]-20
        w=F.softmax(self.match[key]*4,dim=-1)
        out=(w*orientations(x)[:,None,:]).sum(-1)*self.gain[None,:]*4+self.bias[None,:]
        return out.tanh()


class NoKeyMatchedReader(nn.Module):
    """Exactly 24 params, same engineered pair features, NO key information.

    A direct capacity-matched ablation of context-conditioned binding. It cannot
    track factor-to-pair permutations independently sampled across examples.
    """
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed+5003)
        self.match=nn.Parameter(torch.zeros(4,4))
        self.gain=nn.Parameter(torch.randn(4)*.25)
        self.bias=nn.Parameter(torch.zeros(4))
    def forward(self,x):
        _tensor(x)
        w=F.softmax(self.match*4,dim=-1)
        out=(orientations(x) @ w.T)*self.gain[None,:]*4+self.bias[None,:]
        return out.tanh()


class NativeKeyBindingReader(nn.Module):
    """Learn contextual binding from native sensory vectors, keeping base frozen.

    Calibrated token features and token identity are NOT exposed directly to
    the factor decoder. Compare fixed random versus separately source-pretrained.
    """
    def __init__(self,source,seed,calibration):
        super().__init__();self.native=source.native
        for p in self.native.parameters():p.requires_grad_(False)
        self.native.eval();torch.manual_seed(seed+5004)
        d=source.native.cfg.d_model
        self.key=nn.Linear(d,4)
        self.payload=nn.Linear(d,4)
        self.gain=nn.Parameter(torch.ones(4)*.1)
        self.bias=nn.Parameter(torch.zeros(4))
        sample=torch.tensor(sorted(set(calibration)),dtype=torch.long)
        with torch.no_grad():z=self._feature(sample)
        self.register_buffer('mean',z.mean((0,1)))
        self.register_buffer('std',z.flatten(0,1).std(0,unbiased=False).clamp_min(.01))
        self.calibration_size=len(sample)
    def _feature(self,x):
        n=self.native
        # The native positional embedding is tested under new 12-token inputs;
        # repeat positional embeddings modulo original 8-context native model.
        idx=torch.arange(12,device=x.device)%n.cfg.context_size
        return n.final_norm(n.blocks(n.token_embedding(x)+n.position_embedding(idx)[None]))
    def forward(self,x):
        _tensor(x);self.native.eval()
        with torch.no_grad():z=self._feature(x)
        z=(z-self.mean)/self.std
        # Each key position j attends to payload locations. No known pair IDs.
        keys=self.key(z[:,:4]);values=self.payload(z[:,4:])
        scores=torch.einsum('bjd,bpd->bjp',keys,values)/2
        weights=scores.softmax(-1)
        position=torch.linspace(-1,1,8,device=x.device)
        raw=(weights*position[None,None,:]).sum(-1)
        return (raw*self.gain[None,:]+self.bias[None,:]).tanh()


def fit(model,transitions,feedback,seed,steps=100):
    if type(seed) is not int or seed not in DEV_SEEDS or type(steps) is not int or steps not in (20,50,100,200):
        raise ValueError('INVALID_DEV_TRAINING_BUDGET')
    anchors=infer_anchors(transitions,feedback)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.06 if isinstance(model,(KeyBindingReader,NoKeyMatchedReader)) else .03,weight_decay=0)
    start=time.process_time()
    for i in range(steps):
        loss=graph_anchor_loss(model,anchors,batch_size=48,seed=seed*1009+i)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return {'optimizer_steps':steps,'pseudo_anchor_presentations':steps*48*4,
            'actions':len(transitions),'verifier_comparisons':len(feedback),
            'component_sizes':[a.verified_component_size for a in anchors],
            'component_counts':[a.component_count for a in anchors],
            'trainable_params':sum(p.numel() for p in params),
            'calibration_unique_rows':getattr(model,'calibration_size',0),
            'source_frozen':None if not hasattr(model,'native') else not any(p.requires_grad for p in model.native.parameters()),
            'cpu_seconds':time.process_time()-start}
