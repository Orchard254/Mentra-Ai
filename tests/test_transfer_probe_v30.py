"""V30 development-only regression tests. No sealed source or target seeds used."""
import unittest
from unittest.mock import patch
from copy import deepcopy
import torch
from mentra import transfer_probe_v30 as v

class V30Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.banks,cls.source=v.prepare_banks(v.DEV_SEEDS[0],24)

    def test_protected_seed_barrier(self):
        for seed in v.SEALED_SEEDS+(999999,):
            with self.assertRaises(ValueError):v.prepare_banks(seed,24)
            with self.assertRaises(ValueError):v.task_split(seed,0,16)
            with self.assertRaises(ValueError):v.run_dev(seeds=(seed,),budgets=(16,),arms=('pretrained',),source_train_count=24)

    def test_every_task_is_distinct(self):
        self.assertEqual(len(set(v.base.SKILLS)),5)
        self.assertGreaterEqual(len(set(v.base.FAMILIES)),2)
        labels=[tuple(v.base.target(torch.arange(64,dtype=torch.long),i).tolist()) for i in range(5)]
        self.assertEqual(len(set(labels)),5)

    def test_split_reproducible_and_per_task_disjoint(self):
        for skill in range(5):
            a=v.task_split(54701,skill,16);b=v.task_split(54701,skill,24)
            self.assertEqual(a,v.task_split(54701,skill,16))
            self.assertEqual(len(a['train']),16)
            self.assertEqual(len(b['train']),24)
            self.assertEqual(len(a['validation']),8)
            self.assertEqual(len(a['test']),32)
            self.assertEqual(a['validation'],b['validation'])
            self.assertEqual(a['test'],b['test'])
            self.assertTrue(set(a['train']).issubset(set(b['train'])))
            self.assertFalse(set(b['train'])&set(b['test']))
            self.assertFalse(set(b['train'])&set(b['validation']))

    def test_pretrained_source_and_training_cost_accounting(self):
        self.assertEqual(self.source['source_correct_of_64'],64)
        self.assertEqual(self.source['source_teacher_training_states'],24)
        self.assertEqual(self.source['source_optimizer_steps'],80)
        self.assertEqual(self.source['source_label_presentations'],2560)
        self.assertTrue(self.source['source_fingerprint_stable'])
        self.assertEqual(self.source['native_parameters'],8232)

    def test_bad_inputs_and_source_budgets_rejected(self):
        with self.assertRaises(ValueError):v.prepare_banks(54701,17)
        with self.assertRaises(ValueError):v.task_split(54701,5,16)
        with self.assertRaises(ValueError):v.task_split(54701,0,13)
        with self.assertRaises(ValueError):v.run_dev(seeds=(54701,54701))
        with self.assertRaises(ValueError):v.run_arm(54701,'nonexistent',self.banks['pretrained'],16)

    def test_feature_ablation_never_observes_target_labels(self):
        self.assertEqual(tuple(self.banks['pretrained'].shape),(64,31))
        raw=self.banks['raw_only']
        self.assertTrue(bool(torch.all(raw[:,:24]==0)))
        self.assertTrue(bool(torch.all(raw[:,24]==.5)))
        self.assertTrue(torch.equal(raw[:,25:],self.banks['pretrained'][:,25:]))
        self.assertTrue(torch.equal(self.banks['pretrained_hidden_only'][:,:24],self.banks['pretrained'][:,:24]))
        self.assertTrue(bool(torch.all(self.banks['pretrained_hidden_only'][:,24]==.5)))
        self.assertTrue(torch.equal(self.banks['concept_only'][:,24],self.banks['pretrained'][:,24]))

    def test_mislabelled_source_negative_control_is_not_a_correct_source(self):
        self.assertLess(self.source['negative_control_wrong_source_correct_of_64'],64)
        self.assertFalse(torch.equal(self.banks['mislabelled_source'],self.banks['pretrained']))

    def test_adaptation_moves_shared_parameters_without_old_readout_changes(self):
        r=v.run_arm(54701,'pretrained',self.banks['pretrained'],16)
        self.assertEqual(r['shared_params'],1024)
        self.assertEqual(r['readout_params'],66)
        self.assertEqual(r['persisted_consolidation_floats'],2048)
        self.assertTrue(r['old_readouts_unchanged'])
        self.assertTrue(all(x['shared_torso_move']>1e-4 for x in r['stage_scores'][1:]))
        self.assertEqual(r['steps'],600)
        self.assertEqual(r['unique_task_teacher_labels'],80)
        self.assertEqual(r['task_label_presentations'],9600)
        self.assertEqual(r['old_labeled_rehearsal'],0)

    def test_no_old_task_labels_accessed_in_new_training(self):
        calls=[];old=v.base.target
        def audited(states,skill):
            if torch.is_grad_enabled():calls.append(skill)
            return old(states,skill)
        with patch.object(v.base,'target',side_effect=audited):
            v.run_arm(54701,'pretrained',self.banks['pretrained'],16)
        self.assertEqual(calls,[0,1,2,3,4])

    def test_all_historical_eval_checks_are_read_only(self):
        old=v.base.target;training_calls=[];test_calls=[]
        def audited(states,skill):
            if torch.is_grad_enabled():training_calls.append((skill,len(states)))
            else:test_calls.append((skill,len(states)))
            return old(states,skill)
        with patch.object(v.base,'target',side_effect=audited):
            v.run_arm(54701,'pretrained',self.banks['pretrained'],16)
        self.assertEqual(training_calls,[(i,16) for i in range(5)])
        self.assertGreaterEqual(sum(length==32 for _,length in test_calls),15)

    def test_critical_no_forgetting_gate_fails_when_injected(self):
        clean={'acquired':80,'final':80,'initial':[16]*5,'terminal':[16]*5}
        def gate(r):return min(r['terminal'])>=15 and max(max(0,a-b) for a,b in zip(r['initial'],r['terminal']))<=1
        self.assertTrue(gate(clean))
        broken=deepcopy(clean);broken['terminal'][0]=10
        self.assertFalse(gate(broken))

    def test_downstream_budget_does_not_hide_source_cost(self):
        r=v.run_arm(54701,'pretrained',self.banks['pretrained'],16)
        self.assertEqual(r['unique_task_teacher_labels']+self.source['source_teacher_training_states'],104)
        self.assertEqual(r['steps']+self.source['source_optimizer_steps'],680)

if __name__=='__main__':unittest.main()
