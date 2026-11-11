"""Fail-closed tests for development-only content-based factor learning."""
import copy
import unittest
from pathlib import Path
import torch
from mentra import native_verifier_feedback_v46 as v46
from mentra.native_relational_chain import RoutedMentra, digest
from mentra.content_reader_v48 import (ContentBagReader, NativeContentAttentionReader,
                                       train_content)
from scripts.benchmark_v47_position_transfer_dev import transport_pools

class ContentReaderV48Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=64701
        rows=v46.examples(cls.seed,'train')
        t=v46.action_triplets(cls.seed,rows)
        f=v46.verifier_pairs(cls.seed,rows)
        cls.transitions, cls.feedback=transport_pools(t,f,'alternating')
        torch.set_num_threads(2)

    def test_budget_counts_locked(self):
        self.assertEqual((len(self.transitions),len(self.feedback)),(512,512))

    def test_scratch_content_reader_permutation_invariance(self):
        model=ContentBagReader(self.seed,self.transitions,self.feedback)
        b=torch.tensor([self.transitions[0][0]],dtype=torch.long)
        a=b.clone();a[:,1:7]=a[:,1:7][:,torch.tensor([5,4,3,2,1,0])]
        self.assertTrue(torch.allclose(model(b),model(a),atol=1e-6,rtol=0))

    def test_reject_protected_and_unknown_seeds(self):
        for forbidden in (64801,64805,64704,0,64701.0,True):
            with self.subTest(seed=forbidden):
                with self.assertRaises(ValueError):
                    ContentBagReader(forbidden,self.transitions,self.feedback)

    def test_reject_missing_feedback_or_actions(self):
        with self.assertRaises(ValueError):
            ContentBagReader(self.seed,self.transitions[:-1],self.feedback)
        with self.assertRaises(ValueError):
            ContentBagReader(self.seed,self.transitions,self.feedback[:-1])

    def test_reject_broken_restoration(self):
        mutated=list(self.transitions)
        b,a,c,j=mutated[0]
        mutated[0]=(b,a,a,j)
        with self.assertRaises(ValueError):
            ContentBagReader(self.seed,tuple(mutated),self.feedback)

    def test_reject_feedback_token_outside_training_support(self):
        mutated=list(self.feedback)
        a,b,j,eq=mutated[0]
        mutated[0]=((31,)+tuple(a[1:]),b,j,eq)
        with self.assertRaises(ValueError):
            ContentBagReader(self.seed,self.transitions,tuple(mutated))

    def test_refuse_unknown_test_token(self):
        model=ContentBagReader(self.seed,self.transitions,self.feedback)
        row=list(self.transitions[0][0]);row[3]=31
        with self.assertRaises(ValueError):
            model(torch.tensor([row],dtype=torch.long))

    def test_bad_input_shapes(self):
        model=ContentBagReader(self.seed,self.transitions,self.feedback)
        with self.assertRaises(ValueError):model(torch.ones(1,7,dtype=torch.long))
        with self.assertRaises(ValueError):model(torch.ones(1,8,dtype=torch.float32))

    def test_gradient_and_zero_supervision_cost(self):
        model=ContentBagReader(self.seed,self.transitions,self.feedback)
        c=train_content(model,self.transitions,self.feedback,self.seed,steps=5)
        self.assertEqual(c['factor_truth_labels_used'],0)
        self.assertEqual(c['pseudo_anchor_presentations'],5*4*64)
        self.assertEqual(c['trainable_params'],132)
        self.assertEqual(c['graph_verifier_bits'],512)
        self.assertGreater(model.values.weight.grad.abs().sum().item(),0)

    def test_training_guarded_budgets_and_seeds(self):
        model=ContentBagReader(self.seed,self.transitions,self.feedback)
        for steps in (0,1,49,201,5.0,True):
            with self.assertRaises(ValueError):
                train_content(model,self.transitions,self.feedback,self.seed,steps=steps)
        with self.assertRaises(ValueError):
            train_content(model,self.transitions,self.feedback,64801,steps=5)

    def test_native_frozen_during_reader_training(self):
        source=RoutedMentra(self.seed)
        source.add_route(self.seed,0)
        before=digest(source.native.parameters())
        model=NativeContentAttentionReader(source,self.seed,self.transitions,self.feedback)
        self.assertEqual(model.gates.weight.shape,(32,4))
        c=train_content(model,self.transitions,self.feedback,self.seed,steps=5)
        self.assertTrue(c['native_present'])
        self.assertGreater(c['unlabeled_calibration_states'],0)
        self.assertEqual(c['trainable_params'],228)
        self.assertEqual(digest(source.native.parameters()),before)
        self.assertTrue(all(not p.requires_grad for p in source.native.parameters()))

    def test_native_normalization_training_only(self):
        source=RoutedMentra(self.seed);source.add_route(self.seed,0)
        model=NativeContentAttentionReader(source,self.seed,self.transitions,self.feedback)
        self.assertEqual(model.mean.shape,(24,))
        self.assertEqual(model.scale.shape,(24,))
        self.assertGreater(float(model.scale.min()),0)
        self.assertEqual(set(model.support),set(int(x) for q in self.transitions for row in q[:3] for x in row))

if __name__=='__main__':unittest.main()
