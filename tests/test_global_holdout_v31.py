"""V31 development-only global holdout and transfer integrity tests."""
import unittest
from unittest.mock import patch
import torch
from mentra import global_holdout_v31 as v
from mentra import transfer_probe_v30 as base

class GlobalHoldoutV31Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=v.SEEDS[0]
        cls.banks,cls.source=base.prepare_banks(cls.seed,24,source_ids=v.source_subset(cls.seed))

    def test_all_global_holdouts_excluded_from_all_training_and_validation(self):
        for seed in v.SEEDS:
            report=v.audit_global_holdout(seed)
            self.assertEqual(report['global_test_count'],16)
            self.assertEqual(report['source_training_count'],24)
            self.assertEqual(report['heldout_observed_during_any_training_or_validation'],0)
            withheld,pool=v.global_partition(seed)
            self.assertTrue(set(v.source_subset(seed)).issubset(set(pool)))
            for t in range(5):
                for count in v.TRAIN_COUNTS:
                    sp=v.skill_split(seed,t,count)
                    self.assertEqual(sp['test'],withheld)
                    self.assertFalse(set(sp['train'])&set(withheld))
                    self.assertFalse(set(sp['validation'])&set(withheld))

    def test_holdout_and_split_determinism(self):
        for seed in v.SEEDS:
            self.assertEqual(v.global_partition(seed),v.global_partition(seed))
            for t in range(5):
                a=v.skill_split(seed,t,16);b=v.skill_split(seed,t,24)
                self.assertEqual(a['test'],b['test'])
                self.assertEqual(a['validation'],b['validation'])
                self.assertTrue(set(a['train']).issubset(set(b['train'])))

    def test_protected_seeds_blocked(self):
        for seed in base.SEALED_SEEDS+(0,):
            with self.assertRaises(ValueError):v.global_partition(seed)
            with self.assertRaises(ValueError):v.skill_split(seed,0,16)
            with self.assertRaises(ValueError):v.run_dev(seeds=(seed,),budgets=(16,),arms=('pretrained',))

    def test_invalid_source_subset_cannot_be_smuggled(self):
        with self.assertRaises(ValueError):base.prepare_banks(self.seed,24,source_ids=[0]*24)
        with self.assertRaises(ValueError):base.prepare_banks(self.seed,24,source_ids=[0,1])

    def test_routed_shared_updates_and_prior_readout_fingerprints(self):
        r=base.run_arm(self.seed,'pretrained',self.banks['pretrained'],16,splitter=v.skill_split)
        self.assertTrue(r['old_readouts_unchanged'])
        self.assertTrue(all(stage['shared_torso_move']>1e-4 for stage in r['stage_scores'][1:]))
        self.assertEqual(len(r['stage_scores']),5)
        self.assertEqual(r['stage_scores'][-1]['per_skill'][-1]['total'],16)
        self.assertEqual(r['steps'],600)
        self.assertEqual(r['unique_task_teacher_labels'],80)

    def test_global_unseen_labels_not_used_in_any_optimizer_grad_context(self):
        expected={k:set(v.skill_split(self.seed,k,16)['train']) for k in range(5)}
        ids_seen=[]; original=base.base.target
        def audit(states,skill):
            if torch.is_grad_enabled():
                ss=set(states.tolist());self.assertEqual(ss,expected[skill]);ids_seen.append(skill)
            return original(states,skill)
        with patch.object(base.base,'target',side_effect=audit):
            base.run_arm(self.seed,'pretrained',self.banks['pretrained'],16,splitter=v.skill_split)
        self.assertEqual(ids_seen,list(range(5)))

    def test_source_accuracy_and_heldout_exclusion(self):
        self.assertEqual(self.source['source_correct_of_64'],64)
        self.assertTrue(self.source['source_fingerprint_stable'])
        self.assertEqual(self.source['source_teacher_training_states'],24)
        self.assertTrue(set(v.source_subset(self.seed)).isdisjoint(set(v.global_partition(self.seed)[0])))

    def test_global_test_size_and_retention_accounting(self):
        r=base.run_arm(self.seed,'raw_only',self.banks['raw_only'],24,splitter=v.skill_split)
        ac=sum(s['per_skill'][-1]['test_correct'] for s in r['stage_scores'])
        fin=sum(z['test_correct'] for z in r['stage_scores'][-1]['per_skill'])
        self.assertEqual(r['acquired'],ac);self.assertEqual(r['final'],fin)
        self.assertEqual(r['forgotten'],ac-fin)
        self.assertLessEqual(r['final'],80)

    def test_mutated_global_test_must_fail_integrity_gate(self):
        baseline=v.audit_global_holdout(self.seed)
        self.assertEqual(baseline['heldout_observed_during_any_training_or_validation'],0)
        forbidden=set(v.global_partition(self.seed)[0])
        selected=set(v.source_subset(self.seed));selected.add(next(iter(forbidden)))
        self.assertNotEqual(len(forbidden&selected),0)  # intentional injected violation
        altered=tuple(list(v.source_subset(self.seed))[:23]+[next(iter(forbidden))])
        with patch.object(v,'source_subset',return_value=altered):
            with self.assertRaisesRegex(AssertionError,'GLOBAL_HOLDOUT_LEAKAGE'):
                v.run_dev(seeds=(self.seed,),arms=('pretrained',),budgets=(16,))

    def test_unsupported_budget_rejected(self):
        with self.assertRaises(ValueError):v.skill_split(self.seed,0,8)
        with self.assertRaises(ValueError):v.skill_split(self.seed,6,16)

if __name__=='__main__':unittest.main()
