"""Development-only negative-control tests for positional shortcuts in V47."""
import copy
import unittest

import torch

from scripts.benchmark_v47_position_transfer_dev import (
    transported, transport_pools, cardinality_position_policy,
    recalibrate_reader, run,
)
from mentra.native_factor_recovery_v47 import NativeNormalizedActionReader
from mentra import native_verifier_feedback_v46 as v46
from mentra.native_relational_chain import RoutedMentra, digest


class V47PositionShiftSafeguards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.seed=64701
        cls.rows=v46.examples(cls.seed,'train')
        cls.t=v46.action_triplets(cls.seed,cls.rows)
        cls.f=v46.verifier_pairs(cls.seed,cls.rows)

    def test_reversal_is_exact_bijection_and_keeps_markers(self):
        for sentence in self.rows:
            a=sentence.tokens()
            b=transported(a,'reversed')
            self.assertEqual((a[0],a[7]),(b[0],b[7]))
            self.assertEqual(tuple(reversed(a[1:7])),b[1:7])
            self.assertEqual(sorted(a),sorted(b))
            self.assertEqual(transported(b,'reversed'),a)

    def test_alternating_choice_does_not_change_with_intervention(self):
        for before,after,restored,action in self.t:
            self.assertEqual(transported(before,'alternating')==before,
                             transported(after,'alternating')==after)
            self.assertEqual(transported(before,'alternating'),transported(restored,'alternating'))

    def test_cardinality_finds_relocated_factor_tokens_from_actions(self):
        before,_=transport_pools(self.t,self.f,'original')
        reversed_pairs,_=transport_pools(self.t,self.f,'reversed')
        self.assertEqual(cardinality_position_policy(before),(1,3,5,6))
        self.assertEqual(cardinality_position_policy(reversed_pairs),(6,4,2,1))

    def test_mixed_layout_refuses_unknown_fixed_position(self):
        mixed,_=transport_pools(self.t,self.f,'alternating')
        with self.assertRaisesRegex(ValueError,'NO_UNAMBIGUOUS'):
            cardinality_position_policy(mixed)

    def test_corrupted_restoration_refused(self):
        p=list(self.t)
        before,after,restored,action=p[0]
        p[0]=(before,after,after,action)
        with self.assertRaisesRegex(ValueError,'BAD_ACTION_TRIPLE'):
            cardinality_position_policy(p)

    def test_missing_action_refused(self):
        p=[x for x in self.t if x[3]!=2]
        with self.assertRaisesRegex(ValueError,'MISSING_ACTION'):
            cardinality_position_policy(p)

    def test_equal_cardinality_ambiguity_refused(self):
        # A fake action channel has two indistinguishable changing positions;
        # inventing a token mapping from the earliest slot would be unsafe.
        def row(i):
            return (1,2+i,4+i,6,7,8,9,0)
        records=[]
        for action in range(4):
            for i in range(4):
                before=list(row(0)); after=before.copy()
                if action==0:
                    after[1]=3; after[2]=5
                else:
                    after[3+action]=10+action
                records.append((tuple(before),tuple(after),tuple(before),action))
        with self.assertRaisesRegex(ValueError,'TIED_ACTION'):
            cardinality_position_policy(records)

    def test_recalibration_preserves_native_model_weights(self):
        t,f=transport_pools(self.t,self.f,'reversed')
        source=RoutedMentra(self.seed)
        source.add_route(self.seed,0)
        h=digest(source.native.parameters())
        model=NativeNormalizedActionReader(copy.deepcopy(source),self.seed,t,f)
        self.assertEqual(model.positions,(3,4,2,1))
        updated=recalibrate_reader(model,t,f,cardinality_position_policy(t))
        self.assertEqual(updated.positions,(6,4,2,1))
        self.assertEqual(updated.extra_calibration_passes,1)
        self.assertEqual(h,digest(updated.native.parameters()))
        self.assertTrue(bool(torch.isfinite(updated.feature_scale).all()))

    def test_unregistered_and_protected_seeds_refused_before_pretraining(self):
        for seed in (64801,64802,64805,999,0,-1):
            with self.assertRaisesRegex(ValueError,'DEVELOPMENT_SEEDS_ONLY'):
                run(seed)

    def test_bad_layouts_refused(self):
        with self.assertRaisesRegex(ValueError,'UNKNOWN_LAYOUT'):
            transported(self.rows[0].tokens(),'something-new')
        with self.assertRaisesRegex(ValueError,'BAD_INPUT_SHAPE'):
            transported((1,2,3),'reversed')

if __name__=='__main__':
    unittest.main()
