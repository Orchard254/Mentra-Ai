"""V15 development-only tests for no-replay native shared neural retention."""
import unittest
import torch
from mentra.model import MentraLM
from mentra.neural_concept_bridge import CFG, feature_bank
from mentra.shared_neural_retention import (
    SKILLS,FAMILIES,BASE_DIM,SharedHead,Consolidation,labels,task_bank,
    learn_skill,evaluate,snapshot_hash)
from mentra.shared_neural_retention_study import DEV_SEEDS,partitions,run_seed


class NeuralContinualTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2)

    def test_actual_native_backbone(self):
        self.assertIsInstance(MentraLM(CFG),MentraLM)
        self.assertEqual(MentraLM(CFG).parameter_count(),8232)

    def test_five_skills_three_families(self):
        self.assertEqual(len(SKILLS),5)
        self.assertEqual(set(FAMILIES),{'XOR','AND','OR'})

    def test_inputs_only_raw_and_native_features(self):
        model=MentraLM(CFG)
        bank=feature_bank(model,expose_concept=True)
        self.assertEqual(bank.shape,(64,BASE_DIM))
        self.assertEqual(task_bank(bank,SKILLS[0]).shape,(64,BASE_DIM+5))
        self.assertFalse(torch.equal(task_bank(bank,SKILLS[0])[:,-5:],task_bank(bank,SKILLS[1])[:,-5:]))

    def test_teacher_labels_are_distinct_functions(self):
        s=torch.arange(64,dtype=torch.long)
        targets={tuple(labels(s,name).tolist()) for name in SKILLS}
        self.assertEqual(len(targets),5)
        self.assertEqual(labels(torch.tensor([0,1,2,3],dtype=torch.long),SKILLS[0]).tolist(),[0,1,1,1])

    def test_bad_skills_rejected(self):
        with self.assertRaisesRegex(ValueError,'UNKNOWN_SKILL'):labels(torch.tensor([1]),'bad')
        with self.assertRaisesRegex(ValueError,'INVALID_TASK_FEATURES'):task_bank(torch.zeros(64,31),'bad')

    def test_shared_head_size_and_shape(self):
        h=SharedHead();self.assertEqual(sum(p.numel() for p in h.parameters()),626)
        self.assertEqual(h(torch.zeros((3,36))).shape,(3,2))
        with self.assertRaisesRegex(ValueError,'BAD_FEATURE_SHAPE'):h(torch.zeros(3,35))

    def test_no_regularization_before_acquisition(self):
        h=SharedHead();c=Consolidation(.05)
        self.assertEqual(float(c.penalty(h).detach()),0.)
        self.assertEqual(c.retained_scalars(),0)

    def test_importance_retains_only_parameter_summaries(self):
        h=SharedHead();bank=task_bank(feature_bank(MentraLM(CFG),expose_concept=True),SKILLS[0]);c=Consolidation(.05)
        c.consolidate(h,bank,tuple(range(8)))
        self.assertEqual(c.skills_consolidated,1)
        self.assertEqual(c.sensitivity_forward_calls,8)
        self.assertEqual(c.retained_scalars(),1252)
        self.assertFalse(any(x.requires_grad for x in c.importance))
        self.assertFalse(any(x.requires_grad for x in c.anchor))
        self.assertEqual(float(c.penalty(h).detach()),0.)
        with torch.no_grad():next(h.parameters()).add_(.2)
        self.assertGreater(float(c.penalty(h).detach()),0.)

    def test_learning_first_and_second_skill_no_prior_replay(self):
        torch.manual_seed(17);h=SharedHead();b=feature_bank(MentraLM(CFG),expose_concept=True)
        c=Consolidation(.05)
        t=tuple(range(24))
        first=learn_skill(h,b,t,SKILLS[0],steps=3,seed=123,consolidation=c)
        n=c.sensitivity_forward_calls
        second=learn_skill(h,b,t,SKILLS[1],steps=3,seed=1234,consolidation=c)
        self.assertEqual(first['supervised_presentations'],48)
        self.assertEqual(second['supervised_presentations'],48)
        self.assertEqual(c.sensitivity_forward_calls,n+24)
        self.assertEqual(c.skills_consolidated,2)

    def test_reject_invalid_config_and_states(self):
        with self.assertRaisesRegex(ValueError,'INVALID_CONSOLIDATION_CONFIG'):Consolidation(-1)
        with self.assertRaisesRegex(ValueError,'BAD_WIDTH'):SharedHead(1)
        with self.assertRaisesRegex(ValueError,'INVALID_TRAIN_CONFIG'):
            learn_skill(SharedHead(),torch.zeros(64,31),[0],'bad',steps=1,seed=0)
        with self.assertRaisesRegex(ValueError,'BAD_TRAIN_STATES'):
            learn_skill(SharedHead(),torch.zeros(64,31),[0,0],SKILLS[0],steps=1,seed=0)

    def test_partitions_strictly_disjoint_from_heldout(self):
        for seed in DEV_SEEDS:
            src,test,tr=partitions(seed)
            self.assertEqual((len(src),len(test),len(tr)),(48,16,5))
            self.assertTrue(all(len(x)==24 and not set(x)&set(test) for x in tr.values()))

    def test_stale_frozen_head_never_changes_if_not_updated(self):
        h=SharedHead();digest=snapshot_hash(h)
        copy=SharedHead();copy.load_state_dict(h.state_dict());b=torch.zeros(64,31)
        learn_skill(copy,b,tuple(range(24)),SKILLS[1],steps=2,seed=44)
        self.assertEqual(digest,snapshot_hash(h))
        self.assertNotEqual(digest,snapshot_hash(copy))

    def test_development_integration_and_costs(self):
        d=run_seed(DEV_SEEDS[0],target_steps=12)
        self.assertTrue(d['source_fingerprint_unchanged'])
        self.assertTrue(d['frozen_head_hashes_preserved'])
        self.assertTrue(d['no_target_test_leak'])
        self.assertEqual(d['old_example_replay'],0)
        self.assertEqual(len(d['records']),45)
        self.assertEqual(len(d['training_costs']),15)
        self.assertEqual(d['head_parameters'],626)
        self.assertEqual(d['frozen_per_skill_parameters'],3130)
        self.assertEqual(d['shared_consolidation_scalars'],1252)
        self.assertEqual(d['consolidation_sensitivity_calls'],120)


if __name__=='__main__':unittest.main()
