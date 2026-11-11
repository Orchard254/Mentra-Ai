"""V49 falsification controls: bags identical, only ordered pairs reveal bits."""
import copy
import itertools
import unittest
import inspect
import torch
from mentra import native_verifier_feedback_v46 as v46
from mentra.native_relational_chain import Sentence,RoutedMentra
from mentra.native_lora_factors import toggle_involution
from mentra.relational_reader_v49 import (
    ALL_LAYOUTS, ALL_CODES, PAIR_CODES, DEV_SEEDS, layout_split,
    encode_observation,encode_teacher_pools,ConstantBagControl,
    OrderMomentControl,PairwiseOrderReader,FrozenNativeOrderReader,
    FrozenNativeBilinearOrderReader,fit_graph)
from mentra.verifier_graph_v47 import infer_verifier_anchors,ContradictoryFeedback


def audit_bits(observed):
    """Teacher-only diagnostic reconstruction; NEVER used for model training."""
    return tuple(int(observed.index(b)<observed.index(a)) for a,b in PAIR_CODES)


def audit_order(observed):
    return tuple((next(j for j,p in enumerate(PAIR_CODES) if x in p)) for x in observed[::2])


class V49RelationalDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.seed=64701
        cls.rows=v46.examples(cls.seed,'train')
        cls.source_t=v46.action_triplets(cls.seed,cls.rows)
        cls.source_f=v46.verifier_pairs(cls.seed,cls.rows)
        cls.t,cls.f=encode_teacher_pools(cls.source_t,cls.source_f,cls.seed)

    def test_permutations_disjoint_and_balanced(self):
        parts=layout_split()
        self.assertEqual(len(parts['train']),12)
        self.assertEqual(len(parts['test']),12)
        self.assertEqual(set(parts['train'])|set(parts['test']),set(ALL_LAYOUTS))
        self.assertFalse(set(parts['train'])&set(parts['test']))
        for group in parts.values():
            for factor in range(4):
                self.assertEqual({p.index(factor) for p in group},set(range(4)))

    def test_unseen_layouts_never_enter_training_pairs(self):
        train=set(layout_split()['train'])
        test=set(layout_split()['test'])
        for t in self.t[:150]:
            for row in t[:3]:
                self.assertIn(audit_order(row),train)
                self.assertNotIn(audit_order(row),test)
        for s in v46.examples(64701,'test')[:50]:
            row=encode_observation(s.tokens(),64701,'test')
            self.assertIn(audit_order(row),test)
            self.assertNotIn(audit_order(row),train)

    def test_same_bag_for_all_16_factor_combinations(self):
        items=[]
        for voice,verbbit,neg,past in itertools.product((0,1),repeat=4):
            sentence=Sentence(0,1,verbbit,voice,neg,past)
            items.append(encode_observation(sentence.tokens(),64701))
        self.assertEqual(len(set(items)),16)
        self.assertEqual({tuple(sorted(r)) for r in items},{ALL_CODES})

    def test_orientation_factors_grounded_but_not_provided_to_training(self):
        for part in ('train','test'):
            for sentence in v46.examples(64701,'test')[:100]:
                code=encode_observation(sentence.tokens(),64701,part)
                self.assertEqual(audit_bits(code),v46.state(sentence))

    def test_actions_stay_involutive_and_flip_only_named_bit(self):
        for raw in v46.examples(64701,'train')[:50]:
            for channel in range(4):
                before=encode_observation(raw.tokens(),64701)
                after=encode_observation(toggle_involution(raw,channel).tokens(),64701)
                restored=encode_observation(toggle_involution(toggle_involution(raw,channel),channel).tokens(),64701)
                self.assertEqual(before,restored)
                self.assertEqual(sum(a!=b for a,b in zip(audit_bits(before),audit_bits(after))),1)
                self.assertNotEqual(before,after)
                self.assertEqual(audit_order(before),audit_order(after))
                self.assertEqual(audit_bits(before)[channel]^audit_bits(after)[channel],1)

    def test_source_budgets_retain_truthful_verifier_records(self):
        self.assertEqual((len(self.t),len(self.f)),(512,512))
        self.assertTrue(all(b==c and b!=a for b,a,c,j in self.t))
        self.assertTrue(all(int(audit_bits(a)[j]==audit_bits(b)[j])==same for a,b,j,same in self.f))
        self.assertEqual({tuple(sorted(row)) for t in self.t for row in t[:3]},{ALL_CODES})
        self.assertEqual({tuple(sorted(row)) for f in self.f for row in f[:2]},{ALL_CODES})
        self.assertFalse(any(audit_bits(row) in v46.HELDOUT_STATES for t in self.t for row in t[:2]))
        self.assertFalse(any(audit_bits(row) in v46.HELDOUT_STATES for f in self.f for row in f[:2]))

    def test_graph_no_ground_truth_targets_and_nonempty_anchor(self):
        anchors=infer_verifier_anchors(self.t,self.f)
        self.assertEqual(len(anchors),4)
        self.assertTrue(all(a.verified_component_size>=8 for a in anchors))
        # Teacher audits are restricted to TESTS. Operational fit sees graph pseudo bits only.
        source=inspect.getsource(fit_graph)
        self.assertNotIn('v46.state(',source)
        self.assertNotIn('target_state(',source)

    def test_corrupted_verifier_cycle_fails(self):
        a,b,j,same=self.f[0]
        with self.assertRaises(ContradictoryFeedback):
            infer_verifier_anchors(self.t,self.f+((a,b,j,1-same),))

    def test_missing_teacher_budget_fails(self):
        with self.assertRaises(ValueError):encode_teacher_pools(self.source_t[:-1],self.source_f,64701)
        with self.assertRaises(ValueError):encode_teacher_pools(self.source_t,self.source_f[:-1],64701)
        with self.assertRaises(ValueError):fit_graph(PairwiseOrderReader(64701),self.t[:-1],self.f,64701,steps=20)

    def test_protected_seeds_and_unsupported_layouts_refused(self):
        row=self.rows[0].tokens()
        for seed in (64801,64805,64704,0,64701.0,True):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):encode_observation(row,seed)
        for part in ('dev','heldout','original','unknown'):
            with self.assertRaises(ValueError):encode_observation(row,64701,part)

    def test_wrong_source_row_refused(self):
        bad=list(self.rows[0].tokens());bad[3]=2
        with self.assertRaises(ValueError):encode_observation(bad,64701)
        with self.assertRaises(ValueError):encode_observation((4,5),64701)

    def test_bag_identical_predictions_for_opposite_bit_states(self):
        model=ConstantBagControl(64701)
        a=Sentence(0,1,0,0,0,0)
        b=Sentence(0,1,1,1,1,1)
        inp=torch.tensor([encode_observation(s.tokens(),64701) for s in (a,b)])
        self.assertTrue(torch.equal(model(inp)[0],model(inp)[1]))
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),132)

    def test_order_moment_matches_bag_parameter_count(self):
        bag=ConstantBagControl(64701)
        positional=OrderMomentControl(64701)
        self.assertEqual(sum(p.numel() for p in bag.parameters() if p.requires_grad),
                         sum(p.numel() for p in positional.parameters() if p.requires_grad))
        self.assertEqual(sum(p.numel() for p in positional.parameters() if p.requires_grad),132)

    def test_pairwise_scratch_table_compact_not_privileged(self):
        model=PairwiseOrderReader(64701)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),260)
        self.assertEqual(set(model.state_dict())-{'tri_i','tri_j'},{'table','bias'})
        inp=torch.tensor([self.t[0][0]],dtype=torch.long)
        y=model(inp).sum()
        y.backward()
        self.assertGreater(float(model.table.grad.abs().sum()),0.0)

    def test_pairwise_rejects_unsupported_observation(self):
        m=PairwiseOrderReader(64701)
        good=list(self.t[0][0]);good[0]=good[1]
        with self.assertRaises(ValueError):m(torch.tensor([good],dtype=torch.long))
        with self.assertRaises(ValueError):m(torch.ones(1,7,dtype=torch.long))
        with self.assertRaises(ValueError):m(torch.ones(1,8,dtype=torch.float32))

    def test_native_params_frozen_under_training(self):
        source=RoutedMentra(64701);source.add_route(64701,0)
        calibration=[row for item in self.t for row in item[:2]]
        model=FrozenNativeBilinearOrderReader(source,64701,calibration)
        base=[p.detach().clone() for p in source.native.parameters()]
        cost=fit_graph(model,self.t,self.f,64701,steps=20)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(base,source.native.parameters())))
        self.assertTrue(cost['source_params_frozen'])
        self.assertEqual(cost['trainable_params'],2308)
        self.assertEqual(cost['actions'],512)
        self.assertEqual(cost['verifier_bits'],512)
        self.assertEqual(cost['pseudo_anchor_presentations'],20*64*4)

    def test_refuse_unregistered_optimizer_budgets(self):
        model=PairwiseOrderReader(64701)
        for steps in (0,1,19,201,300,True):
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):fit_graph(model,self.t,self.f,64701,steps=steps)

if __name__=='__main__':unittest.main()
