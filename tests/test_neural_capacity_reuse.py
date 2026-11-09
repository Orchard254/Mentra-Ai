"""V17 scoped tests use development seeds only, never fresh evaluation seeds."""
import unittest
import torch
from mentra.model import MentraLM
from mentra.neural_concept_bridge import CFG,feature_bank
from mentra.neural_capacity_reuse import (TASKS,FAMILIES,EXTRA_TASK,TinyOperator,FixedNeuralHead,
    NeuralFamilyPool,expected,operator_inputs,shared_inputs,train_fixed,correct,fingerprint)
from mentra.neural_capacity_reuse_study import DEV_SEEDS,partitions,run_seed


class CapacityReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        cls.bank=feature_bank(MentraLM(CFG),expose_concept=True)

    def test_seven_skills_three_families(self):
        self.assertEqual(len(TASKS),7)
        self.assertEqual(set(FAMILIES),{'XOR','AND','OR'})

    def test_same_626_parameter_head(self):
        for k in ('naive','partition5','partition7'):
            self.assertEqual(sum(p.numel() for p in FixedNeuralHead(k).parameters()),626)

    def test_three_template_cap_is_126_parameters(self):
        self.assertEqual(sum(p.numel() for p in TinyOperator().parameters()),42)
        self.assertEqual(NeuralFamilyPool().report()['expert_parameter_cap'],126)

    def test_task_descriptors_are_explicit(self):
        x=operator_inputs(self.bank,'xor_bit2')
        self.assertEqual(tuple(x.shape),(64,2))
        self.assertTrue(torch.equal(x[:,1],self.bank[:,27]))
        self.assertEqual(tuple(shared_inputs(self.bank,'xor_bit2').shape),(64,36))

    def test_labels_are_not_all_identical(self):
        a=torch.arange(64,dtype=torch.long)
        self.assertFalse(torch.equal(expected(a,'xor_bit2'),expected(a,'and_bit3')))
        self.assertFalse(torch.equal(expected(a,'and_bit3'),expected(a,'nand_bit2')))

    def test_partition_5_exhausts_at_sixth(self):
        h=FixedNeuralHead('partition5')
        self.assertFalse(h.supported(TASKS[5]))
        self.assertFalse(h.supported(TASKS[6]))
        with self.assertRaisesRegex(ValueError,'TASK_CAPACITY_EXHAUSTED'):
            h(shared_inputs(self.bank,TASKS[5]),TASKS[5])

    def test_partition_7_reserves_units_for_seven(self):
        m=FixedNeuralHead('partition7')
        self.assertEqual(set(m.assignment.tolist()),set(range(7)))
        self.assertTrue(all(m.supported(t) for t in TASKS))

    def test_disjoint_partition_training_preserves_old_predictions_and_params(self):
        m=FixedNeuralHead('partition7')
        train=range(20);val=range(20,24)
        train_fixed(m,self.bank,train,val,TASKS[0],seed=3,cap=15)
        before=correct(m,self.bank,tuple(range(64)),TASKS[0])
        weight=m.net[0].weight.detach()[m.assignment==0].clone()
        train_fixed(m,self.bank,train,val,TASKS[1],seed=4,cap=15)
        self.assertEqual(before,correct(m,self.bank,tuple(range(64)),TASKS[0]))
        self.assertTrue(torch.equal(weight,m.net[0].weight.detach()[m.assignment==0]))

    def test_capacity_exhausted_pool_refuses_new_fourth_family(self):
        p=NeuralFamilyPool()
        p.experts=[TinyOperator() for _ in range(3)]
        p.fingerprints=[fingerprint(x) for x in p.experts]
        r=p.acquire(self.bank,range(20),range(20,24),EXTRA_TASK,seed=3,cap=1)
        self.assertEqual(r['status'],'CAPACITY_EXHAUSTED_ABSTAIN')
        self.assertEqual(p.score(self.bank,range(24,40),EXTRA_TASK),(0,0))
        self.assertEqual(p.report()['expert_count'],3)

    def test_pool_refuses_duplicate_skill(self):
        p=NeuralFamilyPool(max_experts=1)
        p.acquire(self.bank,range(20),range(20,24),TASKS[0],seed=5,cap=1)
        with self.assertRaisesRegex(ValueError,'DUPLICATE_SKILL'):
            p.acquire(self.bank,range(20),range(20,24),TASKS[0],seed=5,cap=1)

    def test_pool_detects_mutated_expert(self):
        p=NeuralFamilyPool()
        m=TinyOperator()
        p.experts=[m];p.fingerprints=[fingerprint(m)]
        with torch.no_grad():m.net[0].weight[0,0]+=1
        self.assertFalse(p.stable())
        with self.assertRaisesRegex(RuntimeError,'FROZEN_EXPERT_MUTATED'):
            p.acquire(self.bank,range(20),range(20,24),TASKS[0],seed=5,cap=1)

    def test_unmastered_expert_not_published(self):
        p=NeuralFamilyPool()
        r=p.acquire(self.bank,range(20),range(20,24),TASKS[0],seed=3,cap=1)
        self.assertEqual(r['status'],'ACQUISITION_UNMASTERED_ABSTAIN')
        self.assertEqual(p.report()['expert_count'],0)

    def test_wrong_shape_and_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError,'BAD_FROZEN_FEATURE_BANK'):
            operator_inputs(self.bank[:3],TASKS[0])
        with self.assertRaisesRegex(ValueError,'BAD_OPERATOR_INPUT'):
            TinyOperator()(torch.zeros(3,5))
        with self.assertRaisesRegex(ValueError,'UNKNOWN_TASK'):
            expected(torch.arange(64), 'madeup')

    def test_train_validation_and_heldout_separate(self):
        src,held,tasks=partitions(DEV_SEEDS[0]);self.assertEqual(len(held),16)
        for row in tasks.values():
            self.assertFalse(set(row['train'])&set(row['validation']))
            self.assertFalse(set(held)&(set(row['train'])|set(row['validation'])))
        self.assertEqual(len(src),48)

    def test_small_cap_integration_preserves_source_and_costs(self):
        row=run_seed(DEV_SEEDS[0],cap=3)
        self.assertTrue(row['source_fingerprint_unchanged'])
        self.assertTrue(row['random_backbone_unchanged'])
        self.assertEqual(row['old_task_label_rows_replayed'],0)
        self.assertEqual(row['pool_report']['prior_task_labels_replayed'],0)
        self.assertEqual(row['neural_trainable_slots'],626)
        self.assertEqual(row['source_heldout_total'],16)
        self.assertTrue(all(len(v)==7 for v in row['records'].values()))


if __name__=='__main__':unittest.main()
