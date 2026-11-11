"""V50 development protocol: deterministic context binding and hard negatives."""
import unittest
from itertools import product
import torch
from mentra.native_relational_chain import RoutedMentra, digest
from mentra.native_relational_chain import Sentence
from mentra import native_verifier_feedback_v46 as v46
from mentra.context_binding_v50 import (DEV_SEEDS, KEY_CODES, ALL_BAG,
    encode_observation, split_orders, layout_orders, teacher_pools,
    _row, BagControl, StaticPairControl, KeyBindingReader,
    NoKeyMatchedReader, NativeKeyBindingReader, orientations,
    infer_anchors, fit, ContradictoryFeedback)
from scripts.benchmark_v50_context_dev import one,study

class ContextBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=DEV_SEEDS[0]
        cls.rows={p:v46.examples(cls.seed,p) for p in ('train','val','test')}
        cls.t,cls.f=teacher_pools(v46.action_triplets(cls.seed,cls.rows['train']),
                                 v46.verifier_pairs(cls.seed,cls.rows['train']),cls.seed)

    def test_disjoint_key_and_layout_permutations(self):
        for fn in (split_orders,layout_orders):
            s=fn();self.assertEqual(len(s['train']),12);self.assertEqual(len(s['test']),12)
            self.assertFalse(set(s['train'])&set(s['test']))
            self.assertEqual(len(set(s['train'])|set(s['test'])),24)
            for x in s.values():
                for channel in range(4):
                    self.assertEqual({p.index(channel) for p in x},set(range(4)))

    def test_every_observation_identical_token_bag(self):
        a=Sentence(0,1,0,0,0,0)
        b=Sentence(0,1,1,1,1,1)
        c=Sentence(3,5,2,1,0,1)
        for phase in ('train','test'):
            z=[encode_observation(x.tokens(),self.seed,phase) for x in (a,b,c)]
            self.assertEqual(len({tuple(sorted(r)) for r in z}),1)
            self.assertEqual(set(z[0]),set(ALL_BAG))
            self.assertEqual(len(set(z[0])),12)

    def test_hidden_factor_binding_from_visible_key_teacher_only(self):
        for part in ('train','test'):
            for r in self.rows[part][:80]:
                z=encode_observation(r.tokens(),self.seed,part)
                orientation=orientations(torch.tensor([z],dtype=torch.long))[0]
                decoded=tuple(int(orientation[z[j]-20]>0) for j in range(4))
                self.assertEqual(decoded,(r.voice,r.verb%2,r.negative,r.past))

    def test_key_is_stable_during_actions(self):
        self.assertEqual(len(self.t),512);self.assertEqual(len(self.f),512)
        for b,a,c,action in self.t:
            self.assertEqual(b,c);self.assertNotEqual(b,a)
            self.assertEqual(b[:4],a[:4]);self.assertEqual(set(b),set(ALL_BAG))
            self.assertEqual(set(a),set(ALL_BAG))
            self.assertIn(action,range(4))

    def test_bag_and_no_key_controls_are_exactly_invariant(self):
        x=torch.tensor([self.t[0][0]],dtype=torch.long)
        y=x.clone();y[:,:4]=y[:,:4].flip(1)
        for model in (BagControl(self.seed),NoKeyMatchedReader(self.seed)):
            self.assertTrue(torch.equal(model(x),model(y)))
        # The full bag is invariant under legal separate key/payload permutations.
        bag=BagControl(self.seed)
        shuffled=x.clone()
        shuffled[:,:4]=shuffled[:,:4].flip(1)
        shuffled[:,4:]=shuffled[:,4:].flip(1)
        self.assertTrue(torch.equal(bag(x),bag(shuffled)))

    def test_key_reader_has_same_number_of_trainable_parameters_as_no_key(self):
        a=KeyBindingReader(self.seed);b=NoKeyMatchedReader(self.seed)
        self.assertEqual(sum(x.numel() for x in a.parameters()),24)
        self.assertEqual(sum(x.numel() for x in b.parameters()),24)
        x=torch.tensor([self.t[0][0]],dtype=torch.long)
        loss=a(x).square().sum()+a(x).sum()
        loss.backward()
        self.assertGreater(float(a.match.grad.abs().sum()),0)

    def test_strict_rejection_of_malformed_or_unseen_inputs(self):
        x=list(self.t[0][0]);x[0]=x[1]
        for model in (BagControl(self.seed),StaticPairControl(self.seed),NoKeyMatchedReader(self.seed),KeyBindingReader(self.seed)):
            with self.assertRaises(ValueError):model(torch.tensor([x],dtype=torch.long))
            with self.assertRaises(ValueError):model(torch.ones(1,8,dtype=torch.long))
        x=list(self.t[0][0]);x[5],x[1]=x[1],x[5]
        with self.assertRaises(ValueError):_row(x)

    def test_forbid_protected_seeds_and_invalid_budgets(self):
        for seed in (64801,64802,64803,64804,64805,64704):
            with self.assertRaises(ValueError):encode_observation(self.rows['train'][0].tokens(),seed)
            with self.assertRaises(ValueError):one(seed,steps=20,arms=('bag_control',))
            with self.assertRaises(ValueError):study([seed],steps=20,arms=('bag_control',))
            with self.assertRaises(ValueError):fit(KeyBindingReader(self.seed),self.t,self.f,seed,steps=20)
        for steps in (0,19,1,101,201,True):
            with self.assertRaises(ValueError):fit(KeyBindingReader(self.seed),self.t,self.f,self.seed,steps=steps)

    def test_corrupt_parity_label_detected_when_cycle_closes(self):
        a=self.f[0][0]
        # Any vertex cannot have unequal parity to itself.
        bad=list(self.f);bad[0]=(a,a,0,0)
        with self.assertRaises(ContradictoryFeedback):infer_anchors(self.t,bad)

    def test_reject_wrong_feedback_and_triplet_budget(self):
        with self.assertRaises(ValueError):teacher_pools((),self.f,self.seed)
        with self.assertRaises(ValueError):infer_anchors(self.t[:-1],self.f)
        with self.assertRaises(ValueError):fit(KeyBindingReader(self.seed),self.t,self.f[:-1],self.seed,steps=20)

    def test_anchor_targets_consistent_up_to_sign_after_training(self):
        anchors=infer_anchors(self.t,self.f)
        self.assertEqual(len(anchors),4)
        for j,anchor in enumerate(anchors):
            self.assertEqual(anchor.channel,j)
            self.assertGreaterEqual(anchor.verified_component_size,8)
            # Oracle truth used ONLY in the test; is not available in learner.
            mapping={encode_observation(row.tokens(),self.seed,'train'):(row.voice,row.verb%2,row.negative,row.past)
                     for row in self.rows['train']}
            observed={}
            for row,sign in anchor.anchors:
                if row in mapping:observed.setdefault(sign,set()).add(mapping[row][j])
            if observed:
                self.assertTrue(all(len(x)==1 for x in observed.values()))

    def test_protected_factor_states_excluded_from_all_paid_training_records(self):
        heldout=set(v46.HELDOUT_STATES)
        for triple in self.t:
            for item in triple[:3]:
                physical=orientations(torch.tensor([item],dtype=torch.long))[0]
                decoded=tuple(int(physical[item[j]-20]>0) for j in range(4))
                self.assertNotIn(decoded,heldout)
        for rec in self.f:
            for item in rec[:2]:
                physical=orientations(torch.tensor([item],dtype=torch.long))[0]
                decoded=tuple(int(physical[item[j]-20]>0) for j in range(4))
                self.assertNotIn(decoded,heldout)

    def test_trained_reader_depends_on_context_not_merely_payload(self):
        model=KeyBindingReader(self.seed)
        fit(model,self.t,self.f,self.seed,steps=50)
        x=torch.tensor([encode_observation(r.tokens(),self.seed,'test') for r in self.rows['test']],dtype=torch.long)
        y=x.clone();y[:,0],y[:,1]=x[:,1].clone(),x[:,0].clone()
        self.assertTrue(torch.equal(orientations(x),orientations(y)))
        # In the manipulated examples the same payload now assigns two factor
        # channels to different pairs; this must matter to the trained output.
        self.assertGreater(float((model(x)-model(y)).abs().sum().detach()),10.0)

    def test_realized_test_key_orders_are_unseen_and_cover_whole_split(self):
        train_keys=set();test_keys=set()
        for seed in DEV_SEEDS:
            for part,target in (('train',train_keys),('test',test_keys)):
                keys={encode_observation(row.tokens(),seed,part)[:4]
                      for row in v46.examples(seed,part)}
                target.update(keys)
                if part=='test':self.assertGreaterEqual(len(keys),9)
        self.assertFalse(train_keys & test_keys)
        self.assertEqual(len(train_keys),12)
        self.assertEqual(len(test_keys),12)

    def test_frozen_native_source_parameters_do_not_change(self):
        source=RoutedMentra(self.seed);source.add_route(self.seed,0)
        calibration=[x for t in self.t for x in t[:2]]
        model=NativeKeyBindingReader(source,self.seed,calibration)
        before=digest(source.native.parameters())
        cost=fit(model,self.t,self.f,self.seed,steps=20)
        self.assertTrue(cost['source_frozen'])
        self.assertEqual(cost['trainable_params'],208)
        self.assertEqual(digest(source.native.parameters()),before)

    def test_no_key_matched_ablation_fails_where_keyed_reader_succeeds(self):
        yes=KeyBindingReader(self.seed); no=NoKeyMatchedReader(self.seed)
        fit(yes,self.t,self.f,self.seed,steps=50)
        fit(no,self.t,self.f,self.seed,steps=50)
        held=torch.tensor([encode_observation(row.tokens(),self.seed,'test') for row in self.rows['test']],dtype=torch.long)
        target=torch.tensor([[r.voice,r.verb%2,r.negative,r.past] for r in self.rows['test']])
        yh=(yes(held)>0).long(); nh=(no(held)>0).long()
        yr=[max(int((yh[:,j]==target[:,j]).sum()),int((yh[:,j]!=target[:,j]).sum())) for j in range(4)]
        nr=[max(int((nh[:,j]==target[:,j]).sum()),int((nh[:,j]!=target[:,j]).sum())) for j in range(4)]
        self.assertTrue(all(a>b for a,b in zip(yr,nr)))

if __name__=='__main__':unittest.main()
