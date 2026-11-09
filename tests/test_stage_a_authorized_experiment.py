"""Pre-training study checks; this test file performs no optimizer steps."""
import unittest
import torch
from mentra.stage_a_authorized_experiment import (
    ARMS, CHECKPOINTS, EPOCHS, SEEDS, LEARNING_RATE,
    prepare_training_data, prepare_development_data, make_matched_model, dev_report
)
from mentra.relation_study_v2 import split


class StageAProtocolIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.train=prepare_training_data()
        cls.dev=prepare_development_data()

    def test_pre_registered_seed_model_and_metric_schedule(self):
        self.assertEqual(SEEDS, (5201,5202,5203))
        self.assertEqual(ARMS, ('source','shuffled_targets'))
        self.assertEqual(CHECKPOINTS, (0,2,4,8))
        self.assertEqual(EPOCHS, 8)
        self.assertEqual(LEARNING_RATE,0.001)

    def test_canonical_train_and_dev_laws_never_overlap(self):
        pairs={ (k.u,k.v) for k in self.train.keys}
        self.assertEqual(pairs,set(split().train))
        self.assertTrue(pairs.isdisjoint(set(split().selection)))
        self.assertTrue(pairs.isdisjoint(set(split().public_reserved)))
        self.assertEqual(len(self.train.keys),10368)
        self.assertEqual(set(self.train.inputs),{3,6})
        self.assertEqual(sum(len(x.labels) for x in self.dev),1536)
        self.assertTrue(all(x.geometry in ('g0','g1','h0','h1') for x in self.dev))
        self.assertTrue(all(x.geometry not in ('g2','g3') for x in self.dev))

    def test_identical_seed_reinitializes_identical_weights(self):
        one=make_matched_model(5201)
        two=make_matched_model(5201)
        self.assertEqual(sum(p.numel() for p in one.parameters()),16588)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(one.parameters(),two.parameters())))
        with self.assertRaises(ValueError):
            make_matched_model(9999)

    def test_development_scoring_complete_and_cannot_certify_breakthrough(self):
        model=make_matched_model(5201)
        d=dev_report(model,self.dev)
        self.assertFalse(d['global_mastery_certified'])
        self.assertEqual(d['total']['n'],1536)
        self.assertEqual(d['by_stratum']['new_layout']['n'],768)
        self.assertEqual(d['by_stratum']['known_layout']['n'],768)
        self.assertEqual(d['by_stratum']['three_demos']['n'],768)
        self.assertEqual(d['by_stratum']['six_demos']['n'],768)


if __name__ == '__main__':
    unittest.main()
