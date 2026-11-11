"""V34 replay-free operator reuse gates: task family/bit routing is EXTERNALLY supplied."""
import unittest
from unittest.mock import patch
import torch
from mentra import canonical_skill_reuse_v34 as v

class V34Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=v.DEV_SEEDS[0]
        cls.bank,cls.source=v.native_bank(cls.seed)

    def test_protected_seeds_refused(self):
        for seed in v.SEALED_SEEDS+(0,):
            with self.assertRaises(ValueError):v.split(seed)
            with self.assertRaises(ValueError):v.native_bank(seed)
            with self.assertRaises(ValueError):v.run_dev((seed,))

    def test_global_heldout_excluded_everywhere(self):
        for seed in v.DEV_SEEDS:
            primary=v.split(seed)
            heldout=set(primary['test'])
            self.assertEqual(len(heldout),16)
            self.assertFalse(heldout&set(primary['train']))
            for t in range(5):
                for budget in (16,24):
                    part=v.split(seed,t,budget)
                    self.assertEqual(part['test'],primary['test'])
                    self.assertFalse(heldout&set(part['train']))
                    self.assertFalse(heldout&set(part['val']))

    def test_source_native_frozen_and_teacher_budget(self):
        self.assertTrue(self.source['source_frozen'])
        self.assertEqual(self.source['source_correct_of_64'],64)
        self.assertEqual(self.source['source_steps'],80)
        self.assertEqual(self.source['source_unique_labels'],24)
        self.assertEqual(self.source['source_label_presentations'],2560)

    def test_banks_relocate_only_supplied_bit(self):
        b=v.canonical_banks(self.bank)
        self.assertEqual(len(b),5)
        for t,x in enumerate(b):
            self.assertEqual(tuple(x.shape),(64,31))
            self.assertTrue(bool((x[:,:24]==0).all()))
            self.assertTrue(bool((x[:,28:]==0).all()))
            target_bit=self.bank[:,25+v.SKILL_SELECTED_BITS[t]]
            self.assertTrue(torch.equal(x[:,27],target_bit))
            self.assertTrue(torch.equal(x[:,24],self.bank[:,24]))
        self.assertTrue(torch.equal(b[0][0],b[3][0]))

    def test_reuse_works_only_under_supplied_canonicalization(self):
        copy=v.run_arm(self.seed,'canonical_xor_copy_0',self.bank,16)
        cold=v.run_arm(self.seed,'canonical_cold_0',self.bank,16)
        wrong=v.run_arm(self.seed,'canonical_wrong_copy_0',self.bank,16)
        self.assertGreater(copy['skill4_heldout_at_acquisition'],wrong['skill4_heldout_at_acquisition'])
        self.assertGreaterEqual(copy['skill4_heldout_at_acquisition'],cold['skill4_heldout_at_acquisition'])
        self.assertEqual(copy['skill4_steps'],0)
        self.assertEqual(copy['skill4_zero_shot_before_train'],copy['skill4_heldout_at_acquisition'])

    def test_zero_new_teacher_queries_for_reused_fourth_skill(self):
        calls=[];target=v.base.target
        def audited(states,skill):
            if torch.is_grad_enabled():calls.append(skill)
            return target(states,skill)
        with patch.object(v.base,'target',side_effect=audited):
            r=v.run_arm(self.seed,'canonical_xor_copy_0',self.bank,16)
        self.assertEqual(calls,[0,1,2,4])
        self.assertFalse(r['target_teacher_used_for_training_fourth_skill'])
        self.assertEqual(r['stages'][3]['target_unique_teacher_labels'],0)
        self.assertEqual(r['stages'][3]['shared_update_l2'],0)

    def test_source_and_target_costs_not_conflated(self):
        r=v.run_arm(self.seed,'canonical_xor_copy_0',self.bank,24)
        self.assertEqual(r['total_optimizer_steps'],480)
        self.assertEqual(r['total_target_unique_teacher_labels'],96)
        self.assertEqual(r['total_target_label_presentations'],7680)
        self.assertEqual(r['total_target_unique_teacher_labels']+self.source['source_unique_labels'],120)
        self.assertEqual(r['total_optimizer_steps']+self.source['source_steps'],560)
        self.assertEqual(r['net_forgetting'],r['acquired']-r['final'])

    def test_full_five_skill_chain_retention_audit(self):
        r=v.run_arm(self.seed,'canonical_xor_copy_0',self.bank,16)
        self.assertEqual(len(r['stages']),5)
        self.assertTrue(r['last_skill_readouts_frozen'])
        self.assertTrue(all(len(s['test_correct_per_task'])==i+1 for i,s in enumerate(r['stages'])))
        self.assertTrue(all(s['shared_update_l2']>1e-4 for s in r['stages'][1:] if s['steps']>0))

    def test_forgetting_injection_and_acquisition_gate_are_separate(self):
        clean={'stages':[{'test_correct_per_task':[16]*(i+1)} for i in range(5)]}
        self.assertTrue(v.strict_retention_gate(clean)['joint_pass'])
        from copy import deepcopy
        bad=deepcopy(clean)
        bad['stages'][-1]['test_correct_per_task'][0]=9
        self.assertFalse(v.strict_retention_gate(bad)['retention_pass'])
        self.assertFalse(v.strict_retention_gate(bad)['joint_pass'])
        weak=deepcopy(clean)
        weak['stages'][0]['test_correct_per_task'][0]=12
        weak['stages'][-1]['test_correct_per_task'][0]=12
        self.assertTrue(v.strict_retention_gate(weak)['retention_pass'])
        self.assertFalse(v.strict_retention_gate(weak)['acquisition_mastery_pass'])

    def test_invalid_task_rejected(self):
        with self.assertRaises(ValueError):v.split(self.seed,7,16)
        with self.assertRaises(ValueError):v.run_arm(self.seed,'unregistered',self.bank,16)
        with self.assertRaises(ValueError):v.canonical_banks(self.bank,'bad_mode')

if __name__=='__main__':unittest.main()
