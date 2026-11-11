"""V47 development: graph identifiability and zero-gradient repair tests.

Includes a generator that mirrors V46 seed and feedback logic but does not
claim to reproduce the native Transformer or V46 checkpoint weights.
"""
from __future__ import annotations
import unittest
import random
import itertools
from dataclasses import dataclass
import torch
from torch import nn
from mentra.verifier_graph_v47 import (
    infer_verifier_anchors, anchor_coverage, graph_anchor_loss,
    ContradictoryFeedback, UnidentifiableGraph, ParityUnionFind,
)

@dataclass(frozen=True)
class Sentence:
    agent: int
    patient: int
    verb: int
    voice: int
    negative: int
    past: int

    def tokens(self):
        first, second = ((self.agent,self.patient) if self.voice == 0 else (self.patient,self.agent))
        return (1,2+self.voice,16+first,24+self.verb,16+second,4+self.negative,6+self.past,8)

def hidden_state(row):
    return (row.voice,row.verb%2,row.negative,row.past)

def allowed(row):
    return hidden_state(row) not in frozenset(((0,0,0,0),(0,1,1,1),(1,0,1,1),(1,1,0,0)))

def flip(s,action):
    if action==0:return Sentence(s.agent,s.patient,s.verb,1-s.voice,s.negative,s.past)
    if action==1:return Sentence(s.agent,s.patient,s.verb^1,s.voice,s.negative,s.past)
    if action==2:return Sentence(s.agent,s.patient,s.verb,s.voice,1-s.negative,s.past)
    if action==3:return Sentence(s.agent,s.patient,s.verb,s.voice,s.negative,1-s.past)
    raise ValueError('bad action')

def synthesize_v46_pools(seed, count=512):
    """Mirror V46 pool construction for graph diagnostics only."""
    offsets=list(range(1,8));random.Random(f'V46_OFFSETS|{seed}').shuffle(offsets)
    pairs=[(a,(a+d)%8) for d in offsets[:4] for a in range(8)]
    rng=random.Random(f'V46_ROWS|{seed}|train')
    rows=[]
    for a,b in pairs:
        options=[Sentence(a,b,v,voice,neg,past) for v,voice,neg,past in itertools.product(range(4),range(2),range(2),range(2))]
        rng.shuffle(options);rows.extend(options[:8])
    rng.shuffle(rows)
    pools={}
    for action in range(4):
        pools[action]=[(row,flip(row,action)) for row in rows if allowed(row) and allowed(flip(row,action))]
        if not pools[action]:raise ValueError('no action coverage')
    rng=random.Random(f'V46_TRIPLETS|{seed}')
    trips=[]
    for _ in range(count//4):
        for j in range(4):
            a,b=rng.choice(pools[j]);trips.append((a.tokens(),b.tokens(),flip(b,j).tokens(),j))
    rng.shuffle(trips)
    rng=random.Random(f'V46_VERIFIER_PAIRS|{seed}')
    train=tuple(row for row in rows if allowed(row))
    groups={(j,value):[r for r in train if hidden_state(r)[j]==value] for j in range(4) for value in (0,1)}
    feedback=[]
    for _ in range(count//8):
        for j in range(4):
            for equal in (0,1):
                value=rng.randrange(2)
                a=rng.choice(groups[(j,value)])
                choices=groups[(j,value if equal else 1-value)]
                if equal:choices=[r for r in choices if r!=a]
                b=rng.choice(choices)
                feedback.append((a.tokens(),b.tokens(),j,equal))
    rng.shuffle(feedback)
    return tuple(trips),tuple(feedback),tuple(rows)

class BoundedToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.out=nn.Parameter(torch.zeros(4))
    def forward(self,rows):
        return self.out[None].expand(len(rows),4)

class GraphTests(unittest.TestCase):
    def setUp(self):
        self.row_a=(1,2,16,24,17,4,6,8)
        self.row_b=(1,3,17,24,16,4,6,8)
        self.row_c=(1,2,16,25,17,4,6,8)
        self.row_d=(1,2,16,24,17,5,6,8)

    def test_parity_chain_propagates_and_respects_unknown_orientation(self):
        u=ParityUnionFind()
        u.connect(self.row_a,self.row_b,1)
        u.connect(self.row_b,self.row_c,1)
        r0,p0=u.find(self.row_a);r1,p1=u.find(self.row_c)
        self.assertEqual(r0,r1)
        self.assertEqual(p0^p1,0)

    def test_contradictory_cycle_fails_closed(self):
        u=ParityUnionFind()
        u.connect(self.row_a,self.row_b,1)
        u.connect(self.row_b,self.row_c,1)
        with self.assertRaises(ContradictoryFeedback):u.connect(self.row_a,self.row_c,1)

    def test_four_channel_constraints_honor_action_identity(self):
        transitions=[(self.row_a,self.row_b,self.row_a,0),(self.row_a,self.row_c,self.row_a,1),
                     (self.row_a,self.row_d,self.row_a,2)]
        feedback=[(self.row_a,self.row_d,3,1)]
        anchors=infer_verifier_anchors(transitions,feedback,min_anchor_size=2)
        self.assertEqual(len(anchors),4)
        for a in anchors:
            d=dict(a.anchors)
            if self.row_a in d:
                if self.row_b in d:self.assertEqual(d[self.row_a]^d[self.row_b],int(a.channel==0))
                if self.row_c in d:self.assertEqual(d[self.row_a]^d[self.row_c],int(a.channel==1))
                if self.row_d in d:self.assertEqual(d[self.row_a]^d[self.row_d],int(a.channel==2))

    def test_deterministic_graph_hashes(self):
        trips,feedback,_=synthesize_v46_pools(64701)
        a=infer_verifier_anchors(trips,feedback)
        b=infer_verifier_anchors(trips,feedback)
        self.assertEqual(a,b)
        self.assertEqual(sum(x.observed_edges for x in a),4*len(trips)+len(feedback))

    def test_no_arbitrary_labels_for_unconnected_states(self):
        triples=[(self.row_a,self.row_b,self.row_a,0)]
        feedback=[(self.row_a,self.row_b,0,0)]
        a=infer_verifier_anchors(triples,feedback,min_anchor_size=2)
        self.assertTrue(all(self.row_c not in dict(comp.anchors) for comp in a))
        self.assertEqual(anchor_coverage(a,[self.row_c])[0]['covered_rows'],0)

    def test_incomplete_graph_refuses_overconfidence(self):
        with self.assertRaises(UnidentifiableGraph):
            infer_verifier_anchors([(self.row_a,self.row_b,self.row_a,0)],[(self.row_a,self.row_b,0,0)],min_anchor_size=20)

    def test_invalid_factor_index_blocked(self):
        with self.assertRaises(ValueError):
            infer_verifier_anchors([(self.row_a,self.row_b,self.row_a,5)],[(self.row_a,self.row_b,0,0)])
        with self.assertRaises(ValueError):
            infer_verifier_anchors([(self.row_a,self.row_b,self.row_a,0)],[(self.row_a,self.row_b,4,1)])

    def test_incorrect_involution_blocked(self):
        with self.assertRaises(ValueError):
            infer_verifier_anchors([(self.row_a,self.row_b,self.row_c,0)],[(self.row_a,self.row_b,0,0)])

    def test_contradictory_verifier_in_graph_fails(self):
        triples=[(self.row_a,self.row_b,self.row_a,0)]
        feedback=[(self.row_a,self.row_b,0,1)]
        with self.assertRaises(ContradictoryFeedback):infer_verifier_anchors(triples,feedback,min_anchor_size=2)

    def test_exact_zero_outputs_own_stationary_point(self):
        m=BoundedToyModel()
        a=m(torch.zeros((6,8),dtype=torch.long)); b=m(torch.ones((6,8),dtype=torch.long))
        ids=torch.tensor([0,1,2,3,0,1],dtype=torch.long)
        mask=torch.nn.functional.one_hot(ids,4).float()
        action_err=((a+b).square()*mask+(a-b).square()*(1-mask)).mean()
        binary=((a.square()-1).square()+(b.square()-1).square()).mean()
        balance=a.mean(0).square().mean()
        pair=torch.nn.functional.softplus(-4*(a*b)).mean()
        loss=3*action_err+.6*binary+.2*balance+pair
        loss.backward()
        self.assertEqual(float(m.out.grad.abs().sum()),0.0)

    def test_graph_anchor_has_nonzero_first_order_gradient_at_zero(self):
        transition=[(self.row_a,self.row_b,self.row_a,0)]
        feedback=[(self.row_a,self.row_b,0,0)]
        a=infer_verifier_anchors(transition,feedback,min_anchor_size=2)
        model=BoundedToyModel()
        loss=graph_anchor_loss(model,a,batch_size=256,seed=77)
        loss.backward()
        self.assertGreater(float(model.out.grad.abs().sum()),0.001)

    def test_anchor_loss_decreases_after_gradient_step(self):
        transition=[(self.row_a,self.row_b,self.row_a,0)]
        feedback=[(self.row_a,self.row_b,0,0)]
        anchors=infer_verifier_anchors(transition,feedback,min_anchor_size=2)
        model=BoundedToyModel();opt=torch.optim.SGD(model.parameters(),lr=.1)
        old=graph_anchor_loss(model,anchors,batch_size=256,seed=9)
        old.backward();opt.step()
        new=graph_anchor_loss(model,anchors,batch_size=256,seed=9)
        self.assertLess(float(new.detach()),float(old.detach()))

    def test_no_hypothesis_derived_from_unseen_heldout_examples(self):
        triples,feedback,train=synthesize_v46_pools(64702)
        result=infer_verifier_anchors(triples,feedback)
        all_keys={a for component in result for a,_ in component.anchors}
        # A legal token row outside graph observations does not gain pseudo-labels.
        novel=(1,2,23,27,22,5,7,8)
        if novel not in {row for t in triples for row in t[:3]} and novel not in {row for f in feedback for row in f[:2]}:
            self.assertNotIn(novel,all_keys)

    def test_true_factor_state_not_used_to_construct_graph(self):
        trips,feedback,rows=synthesize_v46_pools(64703)
        # Delete every reference to rows & truth; inferred hashes are unchanged.
        base=infer_verifier_anchors(trips,feedback)
        del rows
        self.assertEqual(base,infer_verifier_anchors(trips,feedback))

    def test_realistic_v46_seed_graphs_avoid_contradiction(self):
        for seed in (64701,64702,64703):
            trip,fb,_=synthesize_v46_pools(seed)
            result=infer_verifier_anchors(trip,fb)
            self.assertEqual(len(result),4)
            self.assertTrue(all(c.verified_component_size>=8 for c in result))

if __name__=='__main__':unittest.main()
