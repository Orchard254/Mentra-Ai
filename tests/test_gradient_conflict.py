"""V31 development-only invariants and exact old EWC parity."""
from __future__ import annotations
import unittest
from unittest.mock import patch
import torch
from mentra import gradient_conflict as g
from mentra import importance_coverage as v30

class GradientConflictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=g.IDENTITY_SEED
        cls.source,cls.bank,_,cls.sourcehash,cls.acc=g.native_source(cls.seed)

    def test_new_seed_sets_disjoint(self):
        self.assertFalse(set(g.DEV_SEEDS)&set(g.FRESH_SEEDS))
        self.assertEqual(len(g.DEV_SEEDS),5)
        self.assertEqual(len(g.FRESH_SEEDS),5)

    def test_tasks_and_params(self):
        self.assertEqual(len(g.SKILLS),5)
        net=g.RoutedMultiHead()
        self.assertEqual(sum(p.numel() for p in net.parameters()),1354)
        self.assertEqual(sum(p.numel() for p in net.shared.parameters()),1024)

    def test_no_reserved_seed_in_development_split(self):
        with self.assertRaises(ValueError):g.split(g.FRESH_SEEDS[0],-1)
        with self.assertRaises(ValueError):g.split(1,0)

    def test_teacher_blind_disjoint_partitions(self):
        for i in range(5):
            q=g.split(self.seed,i)
            self.assertEqual(len(set(q['train']+q['val']+q['test'])),64)
            self.assertEqual((len(q['train']),len(q['val']),len(q['test'])),(40,8,16))
            self.assertEqual(q,g.split(self.seed,i))

    def test_native_source_full_accuracy(self):
        self.assertEqual(self.acc,64)
        self.assertEqual(g.digest_module(self.source),self.sourcehash)
        self.assertEqual(tuple(self.bank.shape),(64,31))

    def test_gradient_aligned_free_adjustments(self):
        # Two coordinates; only one conflicts with old-anchor restoration.
        p=torch.nn.Parameter(torch.tensor([1.,1.]))
        p.grad=torch.tensor([-1., 1.])
        importance=torch.ones(2)
        weighted_target=torch.zeros(2)
        n,m=g.apply_protection((p,),importance,weighted_target,'conflict_soft')
        self.assertEqual((n,m),(1,2))
        self.assertTrue(torch.allclose(p.grad,torch.tensor([287.,193.])))

    def test_sign_conflict_stronger_than_soft(self):
        a=torch.nn.Parameter(torch.tensor([1.,1.]))
        a.grad=torch.tensor([-1.,1.])
        g.apply_protection((a,),torch.ones(2),torch.zeros(2),'conflict_strong')
        self.assertTrue(torch.allclose(a.grad,torch.tensor([359.,121.])))

    def test_conflict_only_blocks_aligned_correction(self):
        p=torch.nn.Parameter(torch.tensor([1.,1.]))
        p.grad=torch.tensor([-1., 1.])
        g.apply_protection((p,),torch.ones(2),torch.zeros(2),'conflict_only')
        self.assertTrue(torch.allclose(p.grad,torch.tensor([239.,1.])))

    def test_invalid_arm_fail(self):
        p=torch.nn.Parameter(torch.tensor([0.]))
        p.grad=torch.tensor([1.])
        with self.assertRaises(ValueError):g.apply_protection((p,),torch.ones(1),torch.zeros(1),'invalid')

    def test_identical_v30_baseline(self):
        a=g.run_arm(self.seed,'ewc_baseline',self.bank)
        b=v30.run_arm(self.seed,'first8',self.bank)
        self.assertEqual(a['acquisition_correct'],b['acquisition_correct'])
        self.assertEqual(a['final_correct'],b['final_correct'])
        for first,prev in zip(a['stages'],b['stages']):
            self.assertEqual(first['test_score_vector'],[x['test_correct'] for x in prev['score_matrix']])
            self.assertEqual(first['importance_sample_states'],tuple(prev['importance_sample_states']))

    def test_no_previous_skill_target_labels_used_in_train(self):
        old=g.target
        calls=[]
        def track(ids,i):
            calls.append(i)
            return old(ids,i)
        with patch.object(g,'target',track):
            g.run_arm(self.seed,'conflict_soft',self.bank)
        self.assertEqual(calls,[0,1,2,3,4])

    def test_frozen_readouts_and_reused_capacity(self):
        v=g.run_arm(self.seed,'conflict_soft',self.bank)
        self.assertTrue(v['old_readout_hashes_unchanged'])
        self.assertTrue(v['shared_torso_updated_after_skill1'])
        self.assertEqual(v['model_parameter_slots'],1354)
        self.assertEqual(v['consolidation_memory_floats'],2048)
        self.assertEqual(v['source_labels_replayed_during_new_skill'],0)
        self.assertEqual(v['prior_skill_label_rows_retained'],0)

    def test_source_stable_after_trials(self):
        g.run_arm(self.seed,'conflict_strong',self.bank)
        self.assertEqual(g.digest_module(self.source),self.sourcehash)

    def test_routed_model_one_skill_at_time(self):
        b=g.run_arm(self.seed,'conflict_only',self.bank)
        self.assertEqual(b['optimizer_steps'],1100)
        self.assertEqual(b['current_label_presentations'],17600)
        self.assertEqual(len(b['stages']),5)
        self.assertEqual(sum(s['test_score_vector'][-1] for s in b['stages']),b['acquisition_correct'])
        self.assertEqual(sum(b['stages'][-1]['test_score_vector']),b['final_correct'])
        self.assertTrue(all(x['shared_torso_update_l2']>1e-8 for x in b['stages'][1:]))

if __name__=='__main__':unittest.main()
