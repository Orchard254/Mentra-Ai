"""V49 development: order-sensitive factors with *identical input bags*.

Synthetic task: four pairs of distinctive tokens; a factor is the orientation
of its token pair, while the order of all four pairs changes between examples.
Each of 16 factor states contains the exact SAME eight token IDs, so no
permutation-invariant bag-of-IDs can recover the factors. Source sentence
semantics and the action/equivalence teacher are used to GENERATE observations,
not to train factor outputs with hidden labels. This is an engineered grammar,
not proof of general-language reasoning. No protected seeds.
"""
from __future__ import annotations

from itertools import permutations, combinations
import random
import math
import time
import copy

import torch
from torch import nn

from .native_verifier_feedback_v46 import DEV_SEEDS
from .verifier_graph_v47 import infer_verifier_anchors, graph_anchor_loss

# Intentionally all states have the same eight-token multiset.
PAIR_CODES = ((8, 9), (10, 11), (12, 13), (14, 15))
ALL_CODES = tuple(range(8, 16))
ALL_LAYOUTS = tuple(permutations(range(4)))
GENERATOR_VERSION = 'V49_RELATIONAL_PAIRS_V1'


def layout_split():
    order = list(ALL_LAYOUTS)
    random.Random('MENTRA_V49_PREDECLARED_LAYOUT_SPLIT_V1').shuffle(order)
    train, test = tuple(order[:12]), tuple(order[12:])
    assert len(set(train + test)) == 24
    assert all({p.index(f) for p in group} == {0, 1, 2, 3}
               for group in (train, test) for f in range(4))
    return {'train':train, 'test':test}


def _source_parts(raw):
    """Teacher *observation generator only*, never used by learner/loss.

    Original eight-token source: (1,voice,nom,verb,nom,neg,past,8).
    Return four factors plus actor/patient to choose a stable pair permutation.
    The latter is invariant under all four controlled factor interventions.
    """
    raw = tuple(int(x) for x in raw)
    if len(raw)!=8 or raw[0]!=1 or raw[7]!=8 or raw[1] not in (2,3):
        raise ValueError('INVALID_V46_SOURCE_ROW')
    if raw[2] not in range(16,24) or raw[4] not in range(16,24) or raw[2]==raw[4]:
        raise ValueError('BAD_SOURCE_NOUNS')
    if raw[3] not in range(24,28) or raw[5] not in (4,5) or raw[6] not in (6,7):
        raise ValueError('BAD_SOURCE_FACTORS')
    voice=raw[1]-2
    agent,patient = ((raw[2]-16,raw[4]-16) if voice==0
                     else (raw[4]-16,raw[2]-16))
    # Sign of each pair carries one Boolean rule factor.
    factors=(voice,raw[3]%2,raw[5]-4,raw[6]-6)
    return factors,agent,patient


def encode_observation(raw,seed,part='train'):
    if type(seed) is not int or seed not in DEV_SEEDS or part not in ('train','test'):
        raise ValueError('ONLY_EXISTING_DEVELOPMENT_SEEDS_AND_LAYOUTS')
    bits,agent,patient=_source_parts(raw)
    choices=layout_split()[part]
    # Stable across interventions and task outcomes; no factor bits used here.
    chosen=random.Random(f'MENTRA_V49_ORDER|{seed}|{agent}|{patient}|{part}').randrange(len(choices))
    order=choices[chosen]
    result=[]
    for j in order:
        a,b=PAIR_CODES[j]
        result.extend((b,a) if bits[j] else (a,b))
    out=tuple(result)
    assert len(out)==8 and sorted(out)==list(ALL_CODES)
    return out


def encode_teacher_pools(transitions,feedback,seed):
    if len(transitions)!=512 or len(feedback)!=512:
        raise ValueError('UNMATCHED_V46_FEEDBACK_BUDGET')
    t=tuple((encode_observation(b,seed), encode_observation(a,seed),
             encode_observation(c,seed), j) for b,a,c,j in transitions)
    f=tuple((encode_observation(a,seed),encode_observation(b,seed),j,eq)
             for a,b,j,eq in feedback)
    if not all(b==c and b!=a for b,a,c,j in t):
        raise AssertionError('ENCODED_ACTION_INVOLUTION_FAILURE')
    if not all(sorted(x)==list(ALL_CODES) for rec in t for x in rec[:3]):
        raise AssertionError('TOKEN_BAG_LEAK')
    return t,f


class ConstantBagControl(nn.Module):
    """V48-style token-ID bag; uninformative by construction on V49."""
    def __init__(self,seed):
        super().__init__()
        torch.manual_seed(seed+4901)
        self.embedding=nn.Embedding(32,4)
        nn.init.normal_(self.embedding.weight,0,.02)
        self.bias=nn.Parameter(torch.zeros(4))
    def forward(self,x):
        _input(x)
        return (self.embedding(x.sort(dim=1).values).sum(1)/math.sqrt(8)+self.bias).tanh()


class OrderMomentControl(ConstantBagControl):
    """Matched 132-parameter control: adds only sequence-order weighting.

    Relative token order can be represented by the difference between the
    positions of two identifiable token IDs. No explicit token-pair products.
    This is a SHORTCUT/POSITIONAL BASELINE, not evidence of causal semantics.
    """
    def __init__(self,seed):
        super().__init__(seed)
        self.register_buffer('position_coeff',torch.linspace(-1.0,1.0,8))
    def forward(self,x):
        _input(x)
        return ((self.embedding(x)*self.position_coeff[None,:,None]).sum(1)/4+
                self.bias).tanh()


def _input(x):
    if not isinstance(x,torch.Tensor) or x.dtype!=torch.long or x.ndim!=2 or x.shape[1]!=8:
        raise ValueError('BAD_RELATIONAL_INPUT')
    if any(sorted(row)!=list(ALL_CODES) for row in x.tolist()):
        raise ValueError('UNSUPPORTED_RELATIONAL_TOKEN_MULTISET')


class PairwiseOrderReader(nn.Module):
    """Learn pair-order rules through trainable antisymmetric token interactions.

    No supplied per-factor token coordinates, no hidden factor states, no
    source model. A_{factor,token_i,token_j} is evaluated for ordered i<j.
    Nonzero *first-order* output gradients at zero initialization.
    """
    def __init__(self,seed):
        super().__init__()
        torch.manual_seed(seed+4902)
        self.table=nn.Parameter(torch.zeros(4,8,8))
        self.bias=nn.Parameter(torch.zeros(4))
        self.register_buffer('tri_i',torch.tensor([i for i,j in combinations(range(8),2)]))
        self.register_buffer('tri_j',torch.tensor([j for i,j in combinations(range(8),2)]))
    def forward(self,x):
        _input(x)
        a=x[:,self.tri_i]-8
        b=x[:,self.tri_j]-8
        # Indexing outputs: (channel, batch, ordered_pair), then (batch,channel)
        z=(self.table[:,a,b]-self.table[:,b,a]).sum(-1).transpose(0,1) / 14.0
        return (z+self.bias).tanh()


class FrozenNativeOrderReader(nn.Module):
    """Same native-feature order readout for frozen scratch / pretrained sources.

    No direct token-ID skip path. Trainable signed position moment over native
    token features; this can express A-before-B order when the 2 token states
    are linearly separable and context doesn't erase them.
    """
    def __init__(self,source,seed,training_rows):
        super().__init__()
        self.native=source.native
        for p in self.native.parameters():p.requires_grad_(False)
        self.native.eval()
        obs=sorted({tuple(x) for x in training_rows})
        if not obs:raise ValueError('MISSING_UNLABELED_CALIBRATION_ROWS')
        batch=torch.tensor(obs,dtype=torch.long)
        with torch.no_grad():
            z=self._features(batch)
            self.register_buffer('mean',z.mean((0,1)))
            self.register_buffer('std',z.flatten(0,1).std(0,unbiased=False).clamp_min(.01))
        torch.manual_seed(seed+4903)
        self.proj=nn.Linear(source.native.cfg.d_model,4)
        nn.init.normal_(self.proj.weight,0,.03)
        nn.init.zeros_(self.proj.bias)
        self.bias=nn.Parameter(torch.zeros(4))
        self.calibration_states=len(obs)
        self.register_buffer('position_coeff',torch.linspace(-1,1,8))
    def _features(self,x):
        n=self.native
        return n.final_norm(n.blocks(n.token_embedding(x)+
                             n.position_embedding(torch.arange(8,device=x.device))[None]))
    def forward(self,x):
        _input(x)
        self.native.eval()
        with torch.no_grad():z=self._features(x)
        z=(z-self.mean)/self.std
        # Trainable content readout, weighted by a *known positional order*.
        # Not an unrestricted relational hypothesis class.
        y=self.proj(z)
        return ((y*self.position_coeff[None,:,None]).sum(1)/4+self.bias).tanh()


class FrozenNativeBilinearOrderReader(FrozenNativeOrderReader):
    """Stronger matched native arm: antisymmetric token-pair bilinear rules.

    Tests whether native source vs random features provide learnable relative
    token relations under the SAME 2,308-value bilinear readout. Native weights
    never receive gradients. No direct token-ID bypass, unlike raw pair table.
    """
    def __init__(self,source,seed,training_rows):
        super().__init__(source,seed,training_rows)
        del self.proj
        torch.manual_seed(seed+4904)
        d=source.native.cfg.d_model
        self.table=nn.Parameter(torch.zeros(4,d,d))
        self.register_buffer('tri_i',torch.tensor([i for i,j in combinations(range(8),2)]))
        self.register_buffer('tri_j',torch.tensor([j for i,j in combinations(range(8),2)]))
    def forward(self,x):
        _input(x)
        self.native.eval()
        with torch.no_grad():z=self._features(x)
        z=(z-self.mean)/self.std
        q=torch.einsum('bid,fde->bife',z,self.table)
        pair=torch.einsum('bife,bje->bfij',q,z)
        result=(pair[:,:,self.tri_i,self.tri_j] -
                pair[:,:,self.tri_j,self.tri_i]).sum(-1) / 28.0
        return (result+self.bias).tanh()


def fit_graph(model,transitions,feedback,seed,*,steps=100):
    if type(seed) is not int or seed not in DEV_SEEDS or steps not in (20,50,100,200):
        raise ValueError('UNREGISTERED_DEVELOPMENT_TRAINING_BUDGET')
    if len(transitions)!=512 or len(feedback)!=512:
        raise ValueError('BUDGET_MISMATCH')
    anchors=infer_verifier_anchors(transitions,feedback)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.04 if isinstance(model,(PairwiseOrderReader,FrozenNativeBilinearOrderReader)) else .012,
                          weight_decay=0)
    start=time.process_time()
    for step in range(steps):
        loss=graph_anchor_loss(model,anchors,batch_size=64,seed=seed*1009+step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return {'steps':steps,'pseudo_anchor_presentations':steps*64*4,
            'actions':len(transitions),'verifier_bits':len(feedback),
            'anchor_component_sizes':[a.verified_component_size for a in anchors],
            'anchor_components':[a.component_count for a in anchors],
            'trainable_params':sum(p.numel() for p in params),
            'source_params_frozen':not any(p.requires_grad for p in model.native.parameters()) if hasattr(model,'native') else None,
            'unlabeled_calibration_rows':getattr(model,'calibration_states',0),
            'process_cpu_seconds':time.process_time()-start}
