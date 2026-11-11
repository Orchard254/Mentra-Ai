"""Ensure position-transfer scoring does not contaminate training graph inputs."""
import unittest
import torch
from mentra import native_verifier_feedback_v46 as v46
from scripts.benchmark_v47_position_transfer_dev import transported,transport_pools
from scripts.evaluate_v48_heldout_layout import unseen_template, UNSEEN_ORDER, run
from scripts.benchmark_v48_content_transfer_dev import run as baseline_run

class V48EvaluationTests(unittest.TestCase):
    def test_out_of_training_template(self):
        rows=v46.examples(64701,'test')
        self.assertEqual(UNSEEN_ORDER,(3,4,5,6,1,2))
        self.assertTrue(all(unseen_template(r.tokens()) != transported(r.tokens(),'alternating') for r in rows))

    def test_unseen_template_is_permutation_not_change_of_semantics(self):
        b=v46.examples(64701,'train')[0].tokens()
        v=unseen_template(b)
        self.assertEqual(v[0],b[0]);self.assertEqual(v[-1],b[-1])
        self.assertEqual(sorted(v[1:7]),sorted(b[1:7]))

    def test_unseen_test_layout_is_not_in_verifier_pool(self):
        seed=64701
        rows=v46.examples(seed,'train')
        actions,feedback=transport_pools(v46.action_triplets(seed,rows),v46.verifier_pairs(seed,rows),'alternating')
        # The only alternate layouts allowed in the train pool are original/reversed.
        original_or_reverse={tuple(x) for q in v46.action_triplets(seed,rows) for x in q[:2]}
        transformed={transported(x,'alternating') for x in original_or_reverse}
        pool={tuple(x) for q in actions for x in q[:2]}
        self.assertEqual(pool,transformed)

    def test_refuse_protected_seed_heldout(self):
        for s in (64801,64805,64704,0,64701.0,True):
            with self.subTest(seed=s):
                with self.assertRaises(ValueError):run(s,steps=5)

    def test_refuse_protected_seed_baseline(self):
        for s in (64801,64805,64704):
            with self.assertRaises(ValueError):baseline_run(s,layouts=('alternating',),steps=5)

    def test_invalid_layout_name_fails_before_training(self):
        with self.assertRaises(ValueError):baseline_run(64701,layouts=('unknown',),steps=5)

if __name__=='__main__':unittest.main()
