"""V32 testable regression and no-cheating gates, development seeds only."""
import unittest
from copy import deepcopy
from unittest.mock import patch
import torch
from mentra import decision_consolidation_v32 as d

class TestV32(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank,cls.native=d.source_bank(d.DEV_SEEDS[0])

    def test_sealed_seeds_are_blocked(self):
        for seed in d.SEALED_SEEDS+(0,):
            with self.assertRaises(ValueError):d.partitions(seed)
            with self.assertRaises(ValueError):d.source_bank(seed)
            with self.assertRaises(ValueError):d.run_dev((seed,))

    def test_global_source_target_and_validation_exclusion(self):
        for seed in d.DEV_SEEDS:
            source=d.partitions(seed)
            all_seen=set(source['train'])
            for task in range(5):
                for count in d.N_TRAIN_OPTIONS:
                    sp=d.partitions(seed,task,count)
                    self.assertEqual(sp['test'],source['test'])
                    self.assertTrue(set(sp['test']).isdisjoint(sp['train']))
                    self.assertTrue(set(sp['test']).isdisjoint(sp['val']))
                    all_seen.update(sp['train']);all_seen.update(sp['val'])
            self.assertTrue(set(source['test']).isdisjoint(all_seen))
            self.assertEqual(len(source['test']),16)

    def test_model_source_truly_frozen_after_source_training(self):
        self.assertTrue(self.native['source_frozen'])
        self.assertEqual(self.native['source_test_correct_of_64'],64)
        self.assertEqual(self.native['source_steps'],80)
        self.assertEqual(self.native['source_train_count'],24)
        self.assertEqual(self.bank.shape,(64,31))

    def test_trace_normalization_preserves_total_importance(self):
        torch.manual_seed(7)
        model=d.v28.RoutedMultiHead()
        xs=self.bank[:8];ys=d.v28.target(torch.arange(8),0)
        orig,_=d.importance_for_task(model,xs,0,'logit',ys)
        changed,diag=d.importance_for_task(model,xs,0,'decision',ys)
        self.assertTrue(torch.allclose(orig.sum(),changed.sum(),atol=1e-5,rtol=1e-5))
        self.assertGreater(float(changed.abs().sum()),0)
        self.assertGreater(diag['trace_scale'],0)
        self.assertGreater(float((orig-changed).abs().sum()),0)
        hard,_=d.importance_for_task(model,xs,0,'hard',ys)
        self.assertTrue(torch.allclose(hard.sum(),orig.sum(),atol=1e-5,rtol=1e-5))

    def test_zero_rehearsal_and_shared_updates(self):
        r=d.run_arm(d.DEV_SEEDS[0],'logit_ewc',self.bank,16)
        self.assertTrue(r['all_readouts_frozen'])
        self.assertTrue(r['shared_updated_every_subsequent_skill'])
        self.assertEqual(r['old_training_labels_replayed'],0)
        self.assertEqual(r['unique_target_training_labels'],80)
        self.assertEqual(r['optimizer_steps'],600)
        self.assertEqual(r['model_parameters'],1354)
        self.assertEqual(r['consolidation_floats'],2048)
        self.assertEqual(len(r['stages']),5)
        self.assertEqual(r['target_label_presentations'],9600)

    def test_instrument_no_prior_task_gradient_labels(self):
        calls=[];original=d.v28.target
        def audit(states,skill):
            if torch.is_grad_enabled():calls.append(skill)
            return original(states,skill)
        with patch.object(d.v28,'target',side_effect=audit):
            d.run_arm(d.DEV_SEEDS[0],'decision_ewc',self.bank,16)
        self.assertEqual(calls,[0,0,1,1,2,2,3,3,4,4])

    def test_forgetting_injection_must_fail_when_clean_passes(self):
        clean={'stages':[{'per_skill':[{'correct':16} for _ in range(i+1)]} for i in range(5)]}
        self.assertTrue(d.strict_retention_gate(clean)['passed'])
        bad=deepcopy(clean);bad['stages'][-1]['per_skill'][0]['correct']=10
        self.assertFalse(d.strict_retention_gate(bad)['passed'])
        self.assertEqual(d.strict_retention_gate(bad)['net_loss'],6)

    def test_invalid_retention_chain_rejected(self):
        with self.assertRaises(ValueError):d.strict_retention_gate({'stages':[]})

    def test_wrong_query_and_invalid_arms_rejected(self):
        for q in (6,-1):
            with self.assertRaises(ValueError):d.partitions(d.DEV_SEEDS[0],q,16)
        with self.assertRaises(ValueError):d.run_arm(d.DEV_SEEDS[0],'oracle',self.bank,16)
        with self.assertRaises(ValueError):d.run_arm(d.DEV_SEEDS[0],'logit_ewc',self.bank,8)

    def test_source_and_current_label_costs_separate(self):
        result=d.run_arm(d.DEV_SEEDS[0],'hard_decision_ewc',self.bank,24)
        self.assertEqual(result['unique_target_training_labels'],120)
        self.assertEqual(result['unique_target_training_labels']+self.native['source_train_count'],144)
        self.assertEqual(result['optimizer_steps']+self.native['source_steps'],680)
        self.assertTrue(all(stage['fisher_samples']==8 for stage in result['stages']))

if __name__=='__main__':unittest.main()
