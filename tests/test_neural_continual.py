"""V28 scoped CPU tests: no fresh reserved seeds used by test suite."""
import unittest
from unittest.mock import patch
import torch
from mentra import neural_continual as n


class TestV28NativeNeuralContinual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=n.DEV_SEEDS[0]
        cls.source,cls.bank,cls.source_meta,cls.source_hash,cls.source_correct=n.build_source(cls.seed)
        cls.shared={arm:n.run_arm(cls.seed,arm,cls.bank) for arm in n.ARMS}
        cls.routed={arm:n.run_multihead_arm(cls.seed,arm,cls.bank) for arm in n.MULTIHEAD_ARMS}

    def test_five_distinct_hand_defined_rule_tasks_and_four_families(self):
        self.assertEqual(len(n.SKILLS),5)
        self.assertEqual(len(set(n.SKILLS)),5)
        self.assertEqual(len(set(n.FAMILIES)),4)
        labels=[tuple(n.target(torch.arange(64,dtype=torch.long),i).tolist()) for i in range(5)]
        self.assertEqual(len(set(labels)),5)

    def test_training_validation_test_disjoint_seed_only(self):
        for skill in range(5):
            p=n.split(self.seed,skill)
            self.assertEqual(tuple(map(len,(p['train'],p['val'],p['test']))),(40,8,16))
            self.assertEqual(set(p['train'])|set(p['val'])|set(p['test']),set(range(64)))
            self.assertFalse(set(p['train'])&set(p['val']))
            self.assertFalse(set(p['train'])&set(p['test']))
            self.assertFalse(set(p['val'])&set(p['test']))
            self.assertEqual(n.split(self.seed,skill),p)
            self.assertFalse(p['teacher_label_used_for_split'])

    def test_source_is_real_native_mentra_and_frozen(self):
        self.assertIsInstance(self.source,n.MentraLM)
        self.assertEqual(self.source_correct,64)
        self.assertEqual(n.digest_module(self.source),self.source_hash)
        self.assertFalse(any(p.requires_grad for p in self.source.parameters()))
        self.assertEqual(self.bank.shape,(64,31))

    def test_shared_head_parameter_count_and_equal_steps(self):
        self.assertEqual({x['head_parameters_per_skill'] for x in self.shared.values()},{1250})
        self.assertEqual({x['total_optimizer_steps'] for x in self.shared.values()},{1100})
        self.assertEqual({x['total_label_presentations'] for x in self.shared.values()},{17600})

    def test_multihead_three_arms_identical_capacity_and_label_budget(self):
        self.assertEqual({x['final_deployed_parameters'] for x in self.routed.values()},{1354})
        self.assertEqual({x['shared_backbone_parameters'] for x in self.routed.values()},{1024})
        self.assertEqual({x['skill_readout_parameters'] for x in self.routed.values()},{66})
        self.assertEqual({x['total_label_presentations'] for x in self.routed.values()},{17600})
        self.assertEqual({x['stages'][0]['deployed_params_after_stage'] for x in self.routed.values()},{1090})
        for x in self.routed.values():
            self.assertEqual(len(x['stages']),5)
            self.assertTrue(all(s['prior_readout_fingerprints_unchanged'] for s in x['stages']))
            self.assertTrue(x['all_prior_readout_fingerprints_unchanged'])

    def test_shared_torso_continues_to_update_for_naive_and_ewc(self):
        for arm in ('multihead_naive','multihead_ewc'):
            x=self.routed[arm]
            self.assertTrue(x['shared_neural_representation_updated_after_skill_one'])
            self.assertTrue(all(s['trained_shared_parameter_l2_change']>0.0001 for s in x['stages'][1:]))

    def test_frozen_control_never_updates_shared_torso_after_first(self):
        x=self.routed['multihead_frozen']
        self.assertFalse(x['shared_neural_representation_updated_after_skill_one'])
        self.assertTrue(all(s['trained_shared_parameter_l2_change']==0 for s in x['stages'][1:]))

    def test_old_readouts_frozen_but_torso_is_not(self):
        x=self.routed['multihead_ewc']
        self.assertTrue(x['all_prior_readout_fingerprints_unchanged'])
        self.assertTrue(x['shared_neural_representation_updated_after_skill_one'])

    def test_multihead_ewc_protection_extra_memory_counted(self):
        self.assertEqual(self.routed['multihead_ewc']['consolidation_memory_floats'],2048)
        self.assertEqual(self.routed['multihead_naive']['consolidation_memory_floats'],0)
        self.assertLess(1354+2048,self.shared['independent_heads']['final_trainable_parameters'])

    def test_independent_head_reference_costs_five_times_single_head(self):
        single=self.shared['naive']
        reference=self.shared['independent_heads']
        self.assertEqual(reference['final_trainable_parameters'],5*single['final_trainable_parameters'])
        self.assertEqual(reference['retention_delta'],0)

    def test_shared_single_head_ewc_retains_more_than_naive_development_seed(self):
        self.assertGreater(self.shared['online_ewc']['final_correct'],self.shared['naive']['final_correct'])

    def test_routed_ewc_retains_more_than_naive_development_seed(self):
        self.assertGreater(self.routed['multihead_ewc']['final_correct'],self.routed['multihead_naive']['final_correct'])
        self.assertGreater(self.routed['multihead_ewc']['final_correct'],self.routed['multihead_frozen']['final_correct'])

    def test_five_skill_accuracy_matrix_full(self):
        for x in [*self.shared.values(),*self.routed.values()]:
            self.assertEqual(len(x['stages']),5)
            for skill,stage in enumerate(x['stages']):
                self.assertEqual(len(stage['per_skill']),skill+1)
                self.assertTrue(all(v['test_total']==16 for v in stage['per_skill']))
            self.assertEqual(x['final_possible'],80)
            self.assertEqual(x['final_correct'],sum(v['test_correct'] for v in x['stages'][-1]['per_skill']))
            self.assertEqual(x['retention_delta'],x['acquisition_correct']-x['final_correct'])

    def test_importance_memory_and_zero_penalty_at_anchor(self):
        mem=n.OnlineConsolidation(3)
        jac=torch.tensor([[1.,2.],[2.,2.],[3.,4.]])
        v=torch.tensor([0.5,0.7,-0.9])
        mem.record(jac,v)
        self.assertEqual(mem.stored_floats(),6)
        self.assertLess(abs(float(mem.penalty(v))),1e-5)
        self.assertGreater(float(mem.penalty(v+0.25)),0)
        self.assertEqual(mem.tasks,1)
        self.assertFalse(hasattr(mem,'old_examples'))

    def test_gradient_projection_actual_delta_is_orthogonal(self):
        protect=n.GradientProtection(5)
        protect.record(torch.eye(5)[:,:2])
        proposed=torch.tensor([3.,-4.,1.,2.,5.])
        corrected=protect.project_delta(proposed)
        self.assertLess(float(torch.linalg.vector_norm(protect.basis.T@corrected)),1e-6)
        self.assertEqual(protect.stored_floats(),10)
        self.assertEqual(protect.tasks,1)

    def test_flat_params_reject_wrong_dim(self):
        m=n.SharedHead()
        with self.assertRaises(ValueError):n.load_flat(m,torch.zeros(20))

    def test_invalid_future_seeds_rejected(self):
        with self.assertRaises(ValueError):n.split(9999,0)
        with self.assertRaises(ValueError):n.split(self.seed,9)
        with self.assertRaises(ValueError):n.target(torch.arange(4,dtype=torch.long),9)
        with self.assertRaises(ValueError):n.run_study([self.seed,self.seed])

    def test_no_old_labeled_task_replay_in_later_optimizers(self):
        # Spy on target() *in grad-enabled contexts*. Evaluation of old tasks
        # runs under no_grad; only the current skill's labels are used for new
        # optimizer updates. Check routed EWC and single-head baseline.
        original=n.target
        calls=[]
        def audited(states,skill):
            if torch.is_grad_enabled():calls.append(skill)
            return original(states,skill)
        with patch.object(n,'target',audited):
            n.run_multihead_arm(self.seed,'multihead_ewc',self.bank)
            n.run_arm(self.seed,'naive',self.bank)
        self.assertEqual(calls,[0,1,2,3,4,0,1,2,3,4])

    def test_new_task_learning_does_not_modify_previously_frozen_head_weights(self):
        x=self.routed['multihead_ewc']
        self.assertTrue(all(s['prior_readout_fingerprints_unchanged'] for s in x['stages']))

    def test_model_output_requires_explicit_task_identity(self):
        m=n.RoutedMultiHead()
        with self.assertRaises(ValueError):m(torch.zeros(1,31),5)
        with self.assertRaises(ValueError):m(torch.zeros(1,30),0)


if __name__=='__main__':unittest.main()
