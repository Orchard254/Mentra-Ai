"""V32 scoped tests only use development/identity seeds, never fresh seeds."""
import unittest
from unittest.mock import patch
import torch
from mentra import proximal_consolidation as p
from mentra import importance_coverage as prior

class ProximalConsolidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=p.IDENTITY_SEED
        cls.model,cls.bank,_,cls.digest,cls.source_acc=p.native_source(cls.seed)

    def test_new_seeds_disjoint(self):
        self.assertFalse(set(p.DEV_SEEDS)&set(p.FRESH_SEEDS))
        self.assertEqual(len(p.DEV_SEEDS),len(p.FRESH_SEEDS))

    def test_native_accuracy_source_hash_stable(self):
        self.assertEqual(self.source_acc,64)
        self.assertEqual(p.digest_module(self.model),self.digest)

    def test_proximal_step_formula_matches_analytic(self):
        q=torch.nn.Parameter(torch.tensor([2.,-1.]))
        imp=torch.tensor([1.,0.])
        weighted=torch.tensor([0.,0.])
        correction=p.proximal_step((q,),imp,weighted,1.)
        expected=torch.tensor([2/(1+2*p.LR*p.EWC_STRENGTH),-1.])
        self.assertTrue(torch.allclose(q.detach(),expected))
        self.assertGreater(correction,0.)

    def test_zero_importance_leaves_current_step_unchanged(self):
        q=torch.nn.Parameter(torch.tensor([1.,2.]))
        p.proximal_step((q,),torch.zeros(2),torch.zeros(2),4.)
        self.assertTrue(torch.equal(q.detach(),torch.tensor([1.,2.])))

    def test_invalid_prox_scale(self):
        q=torch.nn.Parameter(torch.tensor([0.]))
        with self.assertRaises(ValueError):
            p.proximal_step((q,),torch.zeros(1),torch.zeros(1),0)

    def test_split_reproducible_no_label_selection(self):
        for i in range(5):
            a=p.split(self.seed,i)
            self.assertEqual(a,p.split(self.seed,i))
            self.assertEqual((len(a['train']),len(a['val']),len(a['test'])),(40,8,16))
            self.assertEqual(len(set(a['train']+a['val']+a['test'])),64)

    def test_no_invalid_seed(self):
        with self.assertRaises(ValueError):p.split(111,0)
        with self.assertRaises(ValueError):p.split(self.seed,5)
        with self.assertRaises(ValueError):p.run_arm(self.seed,'unsupported',self.bank)

    def test_exact_original_consolidation_baseline(self):
        a=p.run_arm(self.seed,'ewc_baseline',self.bank)
        b=prior.run_arm(self.seed,'first8',self.bank)
        self.assertEqual((a['acquisition_correct'],a['final_correct']),
                         (b['acquisition_correct'],b['final_correct']))
        for x,y in zip(a['stages'],b['stages']):
            self.assertEqual(x['test_vector'],[z['test_correct'] for z in y['score_matrix']])
            self.assertEqual(x['importance_states'],tuple(y['importance_sample_states']))

    def test_no_prior_task_supervision_reuse(self):
        original=p.target
        seen=[]
        def wrap(states,skill):
            seen.append(skill)
            return original(states,skill)
        with patch.object(p,'target',wrap):
            p.run_arm(self.seed,'prox_four',self.bank)
        self.assertEqual(seen,list(range(5)))

    def test_frozen_heads_and_sharing_remains_trainable(self):
        x=p.run_arm(self.seed,'prox_four',self.bank)
        self.assertTrue(x['all_old_readout_hashes_unchanged'])
        self.assertTrue(x['shared_updated_every_later_skill'])
        self.assertEqual((x['stored_model_parameter_slots'],x['protection_float_values']),(1354,2048))
        self.assertEqual(x['old_labeled_examples_replayed'],0)

    def test_equal_supervision_every_arm(self):
        for arm in p.ARMS:
            x=p.run_arm(self.seed,arm,self.bank)
            self.assertEqual((x['optimizer_steps'],x['label_presentations']),(1100,17600))
            self.assertEqual(len(x['stages']),5)
            self.assertEqual(x['final_correct'],sum(x['stages'][-1]['test_vector']))

    def test_all_frozen_source_unchanged_after_proximal(self):
        p.run_arm(self.seed,'prox_diverse',self.bank)
        self.assertEqual(p.digest_module(self.model),self.digest)

if __name__=='__main__':unittest.main()
