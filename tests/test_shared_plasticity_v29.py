"""Development-only safety and accounting gates for V29, never sealed seeds."""
import unittest
from copy import deepcopy
from unittest.mock import patch
import torch
from mentra import shared_plasticity_v29 as v

class V29Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank,cls.src=v.bank_for_seed(v.DEV_SEEDS[0])

    def test_no_protected_seeds(self):
        for seed in v.RESERVED_SEEDS+(9999,):
            with self.assertRaises(ValueError):v.task_split(seed,0)
            with self.assertRaises(ValueError):v.bank_for_seed(seed)
            with self.assertRaises(ValueError):v.run_development((seed,))

    def test_split_no_teacher_labels_and_no_overlap(self):
        for skill in range(5):
            p=v.task_split(v.DEV_SEEDS[0],skill)
            self.assertEqual([len(p[x]) for x in ('train','val','test')],[40,8,16])
            self.assertEqual(len(set(p['train']+p['val']+p['test'])),64)
            self.assertEqual(p,v.task_split(v.DEV_SEEDS[0],skill))

    def test_true_native_source_pretrained_and_frozen(self):
        self.assertEqual(self.src['source_correct_of_64'],64)
        self.assertEqual(self.src['source_final_sha256'],self.src['source_frozen_sha256'])
        self.assertTrue(self.src['source_frozen_after_learning'])
        self.assertEqual(self.src['source_cost']['source_optimizer_steps'],80)
        self.assertEqual(self.src['source_cost']['source_unique_labeled_states'],48)
        self.assertEqual(self.bank['pretrained'].shape,(64,31))

    def test_reuse_disabled_hides_all_native_source_features(self):
        b=self.bank['disabled']
        self.assertTrue(bool(torch.all(b[:,:24]==0)))
        self.assertTrue(bool(torch.all(b[:,24]==.5)))
        self.assertTrue(torch.equal(b[:,25:],self.bank['pretrained'][:,25:]))

    def test_torso_moves_and_prior_readout_frozen(self):
        r=v.run_arm(54501,'pretrained_ewc',self.bank['pretrained'])
        self.assertTrue(r['old_readouts_unchanged'])
        self.assertTrue(all(x['shared_parameter_movement_l2']>1e-4 for x in r['stages'][1:]))
        self.assertEqual(r['persistent_model_params'],1354)
        self.assertEqual(r['extra_consolidation_floats'],2048)
        self.assertEqual(r['rehearsed_prior_labeled_examples'],0)
        self.assertEqual(r['total_steps'],1100)
        self.assertEqual(r['total_current_unique_teacher_labels'],200)
        self.assertEqual(r['heldout_label_reads'],240)

    def test_frozen_ablation_exact_zero_shared_updates(self):
        r=v.run_arm(54501,'pretrained_frozen',self.bank['pretrained'])
        self.assertTrue(all(x['shared_parameter_movement_l2']==0 for x in r['stages'][1:]))
        self.assertTrue(r['old_readouts_unchanged'])

    def test_trust_projection_activates_and_bounds_metric(self):
        torch.manual_seed(123)
        m=v.v28.RoutedMultiHead()
        w=v.flat_shared(m);importance=torch.ones_like(w)
        importance[-3:]=0
        original=w.clone()
        v.load_shared(m,w+1)
        self.assertTrue(v.bound_step(m,importance,importance*original,.02))
        post=v.flat_shared(m)
        self.assertLessEqual(float((v.weighted_drift(post,importance,importance*original)/importance.sum()).sqrt()),.020001)
        self.assertTrue(torch.allclose(post[-3:],original[-3:]+1))

    def test_old_task_labels_absent_during_new_optimizer(self):
        calls=[];old=v.v28.target
        def audit(states,skill):
            if torch.is_grad_enabled():calls.append(skill)
            return old(states,skill)
        with patch.object(v.v28,'target',side_effect=audit):
            r=v.run_arm(54501,'pretrained_adaptive',self.bank['pretrained'])
        self.assertEqual(calls,list(range(5)))
        self.assertLessEqual(r['total_steps'],1100)
        self.assertEqual(r['total_current_unique_teacher_labels'],200)

    def test_injected_forgetting_fails_gate_and_clean_control(self):
        clean={'stages':[{'per_skill':[{'test_correct':16} for _ in range(i+1)],'prior_readouts_unchanged':True} for i in range(5)]}
        self.assertTrue(v.retention_audit(clean)['strict_retention_pass'])
        broken=deepcopy(clean)
        broken['stages'][-1]['per_skill'][0]['test_correct']=11
        self.assertFalse(v.retention_audit(broken)['strict_retention_pass'])
        self.assertEqual(v.retention_audit(broken)['losses_by_skill'][0],5)

    def test_bad_chain_rejected(self):
        with self.assertRaises(ValueError):v.retention_audit({'stages':[]})

if __name__=='__main__':unittest.main()
