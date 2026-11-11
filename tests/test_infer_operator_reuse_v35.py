"""V35 bounded active operator-selection tests. No protected seeds."""
import unittest
from unittest.mock import patch
import torch
from mentra import infer_operator_reuse_v35 as v

class V35Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=v.DEV_SEEDS[0]
        cls.bank,cls.src=v.source_bank(cls.seed)

    def test_sealed_seeds_and_unregistered_budget_blocked(self):
        for seed in v.SEALED_SEEDS+(0,):
            with self.assertRaises(ValueError):v.split(seed)
            with self.assertRaises(ValueError):v.source_bank(seed)
            with self.assertRaises(ValueError):v.run_dev((seed,))
        with self.assertRaises(ValueError):v.split(self.seed,3,8)

    def test_source_remains_frozen_with_measured_pretraining(self):
        self.assertTrue(self.src['source_frozen'])
        self.assertEqual(self.src['source_correct_of_64'],64)
        self.assertEqual(self.src['source_steps'],80)
        self.assertEqual(self.src['source_training_labels'],24)
        self.assertEqual(self.src['source_parameters'],8232)

    def test_global_heldout_never_in_any_training_or_validation_split(self):
        for seed in v.DEV_SEEDS:
            source=v.split(seed)
            heldout=set(source['test'])
            self.assertEqual(len(heldout),16)
            self.assertTrue(heldout.isdisjoint(set(source['train'])))
            for task in range(5):
                for budget in (16,24):
                    part=v.split(seed,task,budget)
                    self.assertEqual(part['test'],source['test'])
                    self.assertTrue(heldout.isdisjoint(part['train']))
                    self.assertTrue(heldout.isdisjoint(part['val']))

    def test_candidate_space_is_three_learned_readouts_by_four_bits(self):
        torch.manual_seed(self.seed+909)
        model=v.base.RoutedMultiHead()
        out=v.infer_mapping(model,self.bank,self.seed,16,'fixed')
        self.assertEqual(out['candidate_count'],12)
        self.assertEqual(out['queries'],8)
        self.assertIn(out['readout'],(0,1,2))
        self.assertIn(out['bit'],v.BITS)
        self.assertEqual(out['candidate_forward_states'],12*16)
        self.assertEqual(len(set(state for state,_ in out['queried_state_labels'])),8)
        self.assertTrue(set(state for state,_ in out['queried_state_labels']).issubset(v.split(self.seed,3,16)['train']))

    def test_teacher_feedback_only_for_current_task_8_samples(self):
        calls=[];original=v.base.target
        def tracked(states,task):
            if task==3 and states.numel()==1:
                calls.append((int(states[0]),bool(torch.is_grad_enabled())))
            return original(states,task)
        with patch.object(v.base,'target',side_effect=tracked):
            r=v.run_arm(self.seed,'active8',self.bank,16)
        self.assertEqual(len(calls),8)
        self.assertFalse(any(has_grad for _,has_grad in calls))
        self.assertEqual(len(set(state for state,_ in calls)),8)
        self.assertTrue(set(state for state,_ in calls).issubset(v.split(self.seed,3,16)['train']))
        self.assertEqual(r['stages'][3]['steps'],0)

    def test_past_skill_labels_never_used_in_new_task_gradient_context(self):
        calls=[];original=v.base.target
        def audited(states,task):
            if torch.is_grad_enabled():calls.append(task)
            return original(states,task)
        with patch.object(v.base,'target',side_effect=audited):
            v.run_arm(self.seed,'active8',self.bank,16)
        self.assertEqual(calls,[0,1,2,4])

    def test_active_and_fresh8_have_equal_unique_label_budget(self):
        a=v.run_arm(self.seed,'active8',self.bank,24)
        f=v.run_arm(self.seed,'fresh8',self.bank,24)
        self.assertEqual(a['target_teacher_queries_unique'],f['target_teacher_queries_unique'])
        self.assertEqual(a['target_teacher_queries_unique'],24*4+8)
        self.assertEqual(a['total_target_train_steps'],480)
        self.assertEqual(f['total_target_train_steps'],600)
        self.assertTrue(a['all_old_readouts_frozen'])
        self.assertEqual(a['model_params'],1354)
        self.assertEqual(a['extra_consolidation_floats'],2048)
        self.assertGreater(a['candidate_forward_states'],0)

    def test_oracle_has_zero_discovery_feedback(self):
        r=v.run_arm(self.seed,'oracle0',self.bank,16)
        self.assertEqual(r['selected_mapping']['queries'],0)
        self.assertEqual(r['target_teacher_queries_unique'],16*4)
        self.assertEqual(r['stages'][3]['shared_update_l2'],0)

    def test_selector_flags_and_controls_explicit(self):
        for invalid in ('unknown','fresh32'):
            with self.assertRaises(ValueError):v.run_arm(self.seed,invalid,self.bank,16)
        model=v.base.RoutedMultiHead()
        with self.assertRaises(ValueError):v.infer_mapping(model,self.bank,self.seed,16,'unsupported')
        with self.assertRaises(ValueError):v.canonical_input(self.bank,6)

if __name__=='__main__':unittest.main()
