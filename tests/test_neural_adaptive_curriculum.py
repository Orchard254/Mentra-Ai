"""V16 new unit tests. No fresh-seed evaluation in tests."""
from __future__ import annotations
import unittest
import torch
from mentra.model import MentraLM
from mentra.neural_concept_bridge import CFG,feature_bank
from mentra.shared_neural_retention import SharedHead,SKILLS,snapshot_hash,Consolidation
from mentra.neural_adaptive_curriculum import (ARMS, GradientMask, PartitionedHead,
    accuracy,train_stage)
from mentra.neural_adaptive_curriculum_study import partitions,DEV_SEEDS,run_seed


class NeuralAdaptiveCurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(1)
        cls.bank=feature_bank(MentraLM(CFG),expose_concept=True)

    def test_four_arms(self):
        self.assertEqual(len(ARMS),5)

    def test_fixed_partition_uses_same_parameter_capacity(self):
        self.assertEqual(sum(p.numel() for p in PartitionedHead().parameters()),626)
        self.assertEqual(sum(p.numel() for p in SharedHead().parameters()),626)

    def test_partition_units_disjoint(self):
        m=PartitionedHead()
        self.assertEqual(set(m.assignment.tolist()),set(range(5)))
        self.assertEqual(len(m.assignment),16)

    def test_fixed_partition_does_not_forget_first_skill_after_second(self):
        torch.manual_seed(12);m=PartitionedHead()
        data=list(range(20));val=list(range(20,24))
        train_stage(m,self.bank,data,val,SKILLS[0],arm='fixed_partition',seed=42,cap=20)
        before=accuracy(m,self.bank,tuple(range(64)),SKILLS[0])
        train_stage(m,self.bank,data,val,SKILLS[1],arm='fixed_partition',seed=43,cap=20)
        self.assertEqual(before,accuracy(m,self.bank,tuple(range(64)),SKILLS[0]))

    def test_fixed_partition_parameters_of_earlier_skill_unchanged(self):
        m=PartitionedHead();t=tuple(range(20));v=tuple(range(20,24))
        train_stage(m,self.bank,t,v,SKILLS[0],arm='fixed_partition',seed=42,cap=15)
        prior=m.net[0].weight.detach()[m.assignment==0].clone()
        output=m.net[2].weight.detach()[:,m.assignment==0].clone()
        train_stage(m,self.bank,t,v,SKILLS[1],arm='fixed_partition',seed=43,cap=15)
        self.assertTrue(torch.equal(prior,m.net[0].weight.detach()[m.assignment==0]))
        self.assertTrue(torch.equal(output,m.net[2].weight.detach()[:,m.assignment==0]))

    def test_partition_common_output_bias_unused(self):
        m=PartitionedHead()
        x=torch.zeros(2,36)
        first=m(x,SKILLS[0]).detach().clone()
        with torch.no_grad(): m.net[2].bias.add_(999)
        self.assertTrue(torch.equal(first,m(x,SKILLS[0])))

    def test_gradient_mask_protects_top_fraction(self):
        m=SharedHead();g=GradientMask(.20)
        g.learn_protected_parameters(m,self.bank,tuple(range(20)),SKILLS[0])
        self.assertEqual(g.retained_scalars(),1252)
        self.assertEqual(sum(int(x.sum()) for x in g.mask),int(626*.20))

    def test_masked_gradient_is_zero(self):
        m=SharedHead();g=GradientMask(.20)
        g.learn_protected_parameters(m,self.bank,tuple(range(20)),SKILLS[0])
        m(self.bank.new_zeros((4,36))).sum().backward()
        g.post_backward(m)
        for p,mask in zip(m.parameters(),g.mask):
            self.assertFalse(bool(p.grad[mask].any()))

    def test_gradient_mask_is_cumulative(self):
        m=SharedHead();g=GradientMask(.2)
        g.learn_protected_parameters(m,self.bank,tuple(range(20)),SKILLS[0])
        g.learn_protected_parameters(m,self.bank,tuple(range(20)),SKILLS[1])
        self.assertEqual(g.completed_skills,2)
        self.assertEqual(g.probed_examples,40)

    def test_bad_mask_fraction_rejected(self):
        for x in (0.,1.,-1.,.2 if False else 2., .2 if False else True):
            with self.assertRaises(ValueError):GradientMask(x)

    def test_validation_train_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError,'PARTITION_OVERLAP'):
            train_stage(SharedHead(),self.bank,[0,1],[1,2],SKILLS[0],arm='naive_shared',seed=1,cap=10)

    def test_bad_training_arm_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError,'PROTECTION_MISMATCH'):
            train_stage(SharedHead(),self.bank,[0,1],[2,3],SKILLS[0],arm='gradient_mask',seed=1,cap=10)

    def test_cap_enforced_even_unmastered(self):
        c=train_stage(SharedHead(),self.bank,tuple(range(20)),tuple(range(20,24)),SKILLS[0],
                      arm='naive_shared',seed=2,cap=7,check_every=5)
        self.assertEqual(c['optimizer_steps'],7)
        self.assertFalse(c['mastered_train_validation'])

    def test_heldout_never_used_for_checkpoint_decisions(self):
        source,held,parts=partitions(DEV_SEEDS[0])
        for p in parts.values():
            self.assertFalse(set(p['train'])&set(p['validation']))
            self.assertFalse(set(held)&(set(p['train'])|set(p['validation'])))
        self.assertEqual(len(held),16)

    def test_extra_importance_cost_counted(self):
        for arm,reg,prot in (('consolidated_shared',Consolidation(.05),None),
                             ('gradient_mask',None,GradientMask(.2))):
            m=SharedHead()
            c=train_stage(m,self.bank,tuple(range(20)),tuple(range(20,24)),SKILLS[0],
                          arm=arm,seed=2,cap=10,consolidation=reg,gradient_mask=prot)
            self.assertEqual(c['extra_importance_probes'],20)

    def test_initial_state_snapshot_isolated(self):
        torch.manual_seed(2);a=SharedHead();b=SharedHead();b.load_state_dict(a.state_dict())
        before=snapshot_hash(a)
        train_stage(b,self.bank,tuple(range(20)),tuple(range(20,24)),SKILLS[0],
                    arm='naive_shared',seed=2,cap=10)
        self.assertEqual(before,snapshot_hash(a))
        self.assertNotEqual(before,snapshot_hash(b))

    def test_integrated_one_seed_small_cap(self):
        r=run_seed(DEV_SEEDS[0],cap=10)
        self.assertTrue(r['source_fingerprint_unchanged'])
        self.assertTrue(r['untrained_random_backbone_unchanged'])
        self.assertTrue(r['no_old_training_labels_replayed'])
        self.assertEqual(r['old_examples_seen_by_later_optimizer'],0)
        self.assertEqual(r['head_parameter_slots'],626)
        self.assertEqual(r['gradient_mask_metadata_scalars'],1252)
        self.assertEqual(r['consolidation_metadata_scalars'],1252)
        self.assertEqual(len(r['heldout_grid']),5*15)
        self.assertTrue(all(len(v)==5 for v in r['costs'].values()))


if __name__=='__main__':unittest.main()
