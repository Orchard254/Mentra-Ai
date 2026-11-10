"""V30 scoped tests: development-only neural importance sampling controls."""
import unittest
from unittest.mock import patch
import torch
from mentra import importance_coverage as m


class TestImportanceCoverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=m.DEV_SEEDS[0]
        cls.native,cls.bank,cls.native_cost,cls.native_hash,cls.native_correct=m.native_source(cls.seed)
        cls.results={arm:m.run_arm(cls.seed,arm,cls.bank) for arm in m.ARMS}

    def test_new_dev_and_reserved_seed_sets_disjoint(self):
        self.assertEqual(len(m.DEV_SEEDS),5)
        self.assertEqual(len(m.FRESH_SEEDS),5)
        self.assertFalse(set(m.DEV_SEEDS)&set(m.FRESH_SEEDS))
        self.assertTrue(all(s not in (54401,54402,54403,54404,54405) for s in m.DEV_SEEDS+m.FRESH_SEEDS))

    def test_real_gradient_pretrained_native_source_immutable(self):
        self.assertIsInstance(self.native,m.MentraLM)
        self.assertEqual(self.native_correct,64)
        self.assertEqual(self.native_cost['source_optimizer_steps'],80)
        self.assertEqual(m.digest_module(self.native),self.native_hash)
        self.assertFalse(any(p.requires_grad for p in self.native.parameters()))

    def test_teacher_independent_seed_only_splits(self):
        for seed in m.DEV_SEEDS:
            for skill in range(5):
                p=m.split(seed,skill)
                self.assertEqual(tuple(map(len,(p['train'],p['val'],p['test']))),(40,8,16))
                self.assertEqual(set(p['train'])|set(p['val'])|set(p['test']),set(range(64)))
                self.assertEqual(len(set(p['train']+p['val']+p['test'])),64)
                self.assertFalse(p['teacher_label_used_for_split'])
                self.assertEqual(m.split(seed,skill),p)

    def test_five_arms_equal_model_capacity_and_target_supervision(self):
        self.assertEqual(set(self.results),set(m.ARMS))
        for a in self.results.values():
            self.assertEqual(a['model_parameters'],1354)
            self.assertEqual(a['protection_memory_floats'],2048)
            self.assertEqual(a['optimizer_steps'],1100)
            self.assertEqual(a['label_presentations'],17600)
            self.assertEqual(a['old_labeled_examples_replayed'],0)
            self.assertEqual(a['possible'],80)

    def test_importance_inputs_are_only_current_training_states(self):
        for method,a in self.results.items():
            for skill,stage in enumerate(a['stages']):
                observed=stage['importance_sample_states']
                train=set(m.split(self.seed,skill)['train'])
                self.assertTrue(set(observed)<=train)
                self.assertEqual(len(set(observed)),len(observed))
                self.assertEqual(len(observed),40 if method=='all40' else 8)

    def test_first8_is_original_unchanged_selection(self):
        for skill,stage in enumerate(self.results['first8']['stages']):
            self.assertEqual(tuple(stage['importance_sample_states']),m.split(self.seed,skill)['train'][:8])

    def test_all40_uses_every_current_training_state(self):
        for skill,stage in enumerate(self.results['all40']['stages']):
            self.assertEqual(tuple(stage['importance_sample_states']),m.split(self.seed,skill)['train'])

    def test_same_first_task_acquisition_before_importance_integration(self):
        scores={arm:res['stages'][0]['test_correct_at_acquisition'] for arm,res in self.results.items()}
        self.assertEqual(len(set(scores.values())),1)

    def test_prev_readouts_remain_bitwise_frozen(self):
        self.assertTrue(all(x['old_readouts_unchanged'] for x in self.results.values()))
        self.assertTrue(all(s['prior_readouts_unchanged'] for x in self.results.values() for s in x['stages']))

    def test_shared_torso_moves_on_subsequent_tasks_all_arms(self):
        for x in self.results.values():
            self.assertTrue(all(stage['shared_parameter_update_l2']>1e-4 for stage in x['stages'][1:]))

    def test_no_old_labeled_examples_used_for_later_optimizer_updates(self):
        calls=[]
        real=m.target
        def tracked(states,skill):
            if torch.is_grad_enabled():calls.append(skill)
            return real(states,skill)
        with patch.object(m,'target',tracked):
            m.run_arm(self.seed,'diverse8',self.bank)
        self.assertEqual(calls,[0,1,2,3,4])

    def test_five_task_stage_matrices_and_accounting(self):
        for x in self.results.values():
            self.assertEqual(len(x['stages']),5)
            self.assertEqual(x['final_correct'],sum(t['test_correct'] for t in x['stages'][-1]['score_matrix']))
            self.assertEqual(x['acquisition_correct'],sum(t['test_correct_at_acquisition'] for t in x['stages']))
            for index,stage in enumerate(x['stages']):
                self.assertEqual(len(stage['score_matrix']),index+1)
                self.assertEqual((stage['optimizer_steps'],stage['current_label_presentations']),(220,3520))

    def test_invalid_seed_and_importance_arm_rejected(self):
        with self.assertRaises(ValueError):m.split(54401,0)
        with self.assertRaises(ValueError):m.split(self.seed,5)
        with self.assertRaises(ValueError):m.choose_samples(None,None,0,tuple(range(40)),'unsupported')
        with self.assertRaises(ValueError):m.run_study([self.seed,self.seed])

    def test_uniform_40_has_greater_importance_compute_than_eight(self):
        self.assertGreater(sum(s['importance_cpu_sec'] for s in self.results['all40']['stages']),sum(s['importance_cpu_sec'] for s in self.results['first8']['stages']))

if __name__=='__main__':unittest.main()
