"""V43 scoped tests. Reserved fresh seeds are never trained by this suite."""
import unittest
import torch
from mentra.native_source_dependency import (
    DEV_SEEDS,FRESH_SEEDS,ARMS,examples,transitions,source_qualified,
    configure_sidecar,score_arm,study_seed
)
from mentra.native_relational_chain import RoutedMentra,tensors,digest
from mentra.native_factor_sidecar import FactorSidecar

class SourceDependencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=DEV_SEEDS[0]
        torch.set_num_threads(2)

    def test_seeds_and_pools(self):
        self.assertFalse(set(DEV_SEEDS)&set(FRESH_SEEDS))
        self.assertEqual((len(DEV_SEEDS),len(FRESH_SEEDS),len(ARMS)),(3,5,5))
        sets={part:examples(self.seed,part) for part in ('train','val','test')}
        self.assertEqual([len(v) for v in sets.values()],[256,96,128])
        pairs=[{(x.agent,x.patient) for x in rows} for rows in sets.values()]
        self.assertFalse(any(pairs[i]&pairs[j] for i in range(3) for j in range(i+1,3)))

    def test_source_gate_uses_validation_and_streak_only(self):
        self.assertTrue(source_qualified(92,180))
        self.assertFalse(source_qualified(91,180))
        self.assertFalse(source_qualified(96,None))
        self.assertFalse(source_qualified(0,20))
        for args in ((97,20),(-1,20),(96,0),(96,-10)):
            with self.assertRaises(ValueError):source_qualified(*args)

    def test_gate_cannot_be_overridden_by_heldout_truth(self):
        # Even a perfect unseen test must not rescue an invalid validation run.
        self.assertFalse(source_qualified(91,180))
        self.assertFalse(source_qualified(96,None))

    def test_action_triplets_are_balanced_and_repeatable(self):
        ds=examples(self.seed,'train')
        a=transitions(self.seed,ds,32);b=transitions(self.seed,ds,32)
        self.assertEqual(a,b)
        self.assertEqual({i:sum(x[3]==i for x in a) for i in range(4)},dict.fromkeys(range(4),8))
        for before,after,twice,action in a:
            self.assertEqual(len(before),8)
            self.assertIn(action,range(4))
            self.assertNotEqual(before,after)

    def test_source_immutability_and_shared_native(self):
        model=RoutedMentra(self.seed);model.add_route(self.seed,0)
        f=FactorSidecar(model,self.seed)
        self.assertIs(f.native,model.native)
        self.assertFalse(any(p.requires_grad for p in model.native.parameters()))
        before=digest(model.native.parameters())
        score_arm(model,self.seed,'full',transitions(self.seed,examples(self.seed,'train'),512),
                  {part:examples(self.seed,part) for part in ('train','val','test')},2)
        self.assertEqual(before,digest(model.native.parameters()))

    def test_bypass_only_has_no_native_gradient_or_forward_contribution(self):
        model=RoutedMentra(self.seed);model.add_route(self.seed,0)
        f=configure_sidecar(FactorSidecar(model,self.seed),'skip_only')
        self.assertEqual(float(f.native_gain),0.)
        self.assertFalse(f.native_gain.requires_grad)
        self.assertFalse(f.delta.weight.requires_grad)
        self.assertFalse(f.proj.requires_grad)
        self.assertTrue(f.skip_projection.requires_grad)
        x=tensors(examples(self.seed,'train')[:4],0)[0]
        with torch.no_grad():
            a=f(x).clone()
            f.proj.add_(5.)
            f.delta.weight.add_(3.)
            b=f(x).clone()
        self.assertTrue(torch.equal(a,b))

    def test_native_only_removes_skip_path(self):
        model=RoutedMentra(self.seed);model.add_route(self.seed,0)
        f=configure_sidecar(FactorSidecar(model,self.seed),'native_only')
        self.assertEqual(float(f.native_gain),1.)
        self.assertFalse(f.native_gain.requires_grad)
        self.assertFalse(f.skip_projection.requires_grad)
        self.assertEqual(float(f.skip_projection.abs().sum()),0.)
        x=tensors(examples(self.seed,'train')[:4],0)[0]
        with torch.no_grad():
            a=f(x).clone()
            f.skip_embedding.weight.add_(10.)
            b=f(x).clone()
        self.assertTrue(torch.equal(a,b))

    def test_ablation_input_mode_validation(self):
        model=RoutedMentra(self.seed);model.add_route(self.seed,0)
        with self.assertRaises(ValueError):configure_sidecar(FactorSidecar(model,self.seed),'oracle_bits')

    def test_short_run_records_gate_and_all_five_arms(self):
        out=study_seed(self.seed,source_steps=5,factor_steps=3)
        self.assertEqual(set(out['arms']),set(ARMS))
        self.assertFalse(out['source_qualification'])
        self.assertEqual(out['arms']['gated_pretrained']['decision'],'ABSTAIN_SOURCE_UNQUALIFIED')
        self.assertEqual(out['arms']['gated_pretrained']['factor_optimizer_steps'],0)
        self.assertEqual(out['arms']['gated_pretrained']['new_covered'],0)
        self.assertTrue(all(a['native_frozen'] and a['old_route_frozen'] for key,a in out['arms'].items() if key!='gated_pretrained'))

    def test_refuse_bad_study_config(self):
        with self.assertRaises(ValueError):study_seed(62202,5,3)
        with self.assertRaises(ValueError):study_seed(self.seed,0,1)
        with self.assertRaises(ValueError):transitions(self.seed,examples(self.seed,'train'),15)

if __name__=='__main__':unittest.main()
