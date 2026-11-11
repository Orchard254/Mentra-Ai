"""V33 exploratory feature-conditioning controls (development only)."""
import unittest
from unittest.mock import patch
import torch
from mentra import feature_conditioning_v33 as v
from mentra import decision_consolidation_v32 as d

class TestV33(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=v.DEV_SEEDS[0]
        cls.bank,cls.source=d.source_bank(cls.seed)

    def test_global_holdout_untouched_by_feature_fit(self):
        part=d.partitions(self.seed);pool=torch.tensor(part['source_non_test_pool'])
        heldout=set(part['test'])
        self.assertTrue(heldout.isdisjoint(part['source_non_test_pool']))
        z=v.transform(self.bank,self.seed,'hidden_zscore')
        self.assertLess(float(z[pool,:24].mean(0).abs().max()),1e-5)
        self.assertLess(float((z[pool,:24].std(0)-1).abs().max()),1e-4)

    def test_all_conditions_keep_fixed_native_feature_shape_and_finite_values(self):
        for arm in v.ARMS:
            x=v.transform(self.bank,self.seed,arm)
            self.assertEqual(tuple(x.shape),(64,31))
            self.assertTrue(bool(torch.isfinite(x).all()))

    def test_controls_are_properly_ablated(self):
        raw=v.transform(self.bank,self.seed,'raw_only')
        concept=v.transform(self.bank,self.seed,'concept_only')
        self.assertTrue(bool((raw[:,:24]==0).all()))
        self.assertTrue(bool((raw[:,24]==.5).all()))
        self.assertTrue(bool((concept[:,:24]==0).all()))
        self.assertTrue(torch.equal(concept[:,24],self.bank[:,24]))
        self.assertTrue(torch.equal(raw[:,25:],self.bank[:,25:]))
        self.assertTrue(torch.equal(concept[:,25:],self.bank[:,25:]))

    def test_source_teacher_not_retrained_in_conditioned_arm(self):
        conditioned=v.transform(self.bank,self.seed,'hidden_pca8')
        r=d.run_arm(self.seed,'logit_ewc',conditioned,16)
        self.assertEqual(r['optimizer_steps'],600)
        self.assertEqual(r['old_training_labels_replayed'],0)
        self.assertTrue(r['all_readouts_frozen'])
        self.assertTrue(r['shared_updated_every_subsequent_skill'])
        self.assertTrue(torch.equal(conditioned[:,24:],self.bank[:,24:]))

    def test_sealed_seed_barrier(self):
        for bad in (55101,0,54901):
            with self.assertRaises(ValueError):v.transform(self.bank,bad,'pretrained')
            with self.assertRaises(ValueError):v.run_dev((bad,))

    def test_invalid_arm_rejected(self):
        with self.assertRaises(ValueError):v.transform(self.bank,self.seed,'future_oracle')

if __name__=='__main__':unittest.main()
