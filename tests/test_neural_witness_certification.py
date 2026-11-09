"""V18 local development tests only, including designed false reuse counterexamples."""
from __future__ import annotations
import unittest
import torch
from torch import nn
from mentra.neural_concept_bridge import source_label
from mentra.neural_capacity_reuse import (TASKS, EXTRA_TASK, NeuralFamilyPool,
                                           TinyOperator, fingerprint, expected, operator_inputs)
from mentra.neural_witness_certification import (WitnessCertifiedPool, choose_witnesses)
from mentra.neural_witness_certification_study import (DEV_SEEDS, partitions,
                                                       run_seed, label_provider)


def synthetic_bank():
    states=torch.arange(64)
    bank=torch.zeros((64,31),dtype=torch.float32)
    bank[:,24]=source_label(states).float()
    for bit in range(6):bank[:,25+bit]=((states>>bit)&1).float()
    return bank


class FalseXOR(nn.Module):
    """Deliberately fake reusable operator that is wrong ONLY at (a=1,b=1)."""
    def forward(self,x):
        a=(x[:,0]>=.5).long();b=(x[:,1]>=.5).long()
        y=a^b
        return torch.stack(((1-y)*50,y*50),dim=-1).float()


def traps():
    bank=synthetic_bank();task='or_bit4'
    ids=tuple(range(64))
    safe=[s for s in ids if not (int(bank[s,24]) and int(bank[s,29]))]
    dangerous=[s for s in ids if int(bank[s,24]) and int(bank[s,29])]
    train=tuple(safe[:20]);val=tuple(safe[20:24])
    reserve=tuple(s for s in ids if s not in train+val)
    assert len(dangerous)>2
    assert set(train+val).isdisjoint(reserve)
    return bank,task,train,val,reserve


class WitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_four_cell_coverage_before_any_label_lookup(self):
        bank,task,train,val,reserve=traps()
        chosen=choose_witnesses(bank,task,reserve,'cells',seed=1)
        self.assertEqual(len(set(chosen)),8)
        cells={(int(bank[s,24]),int(bank[s,29])) for s in chosen}
        self.assertEqual(len(cells),4)
        self.assertTrue(set(chosen).isdisjoint(train+val))

    def test_witness_checks_are_deterministic(self):
        bank,task,train,val,reserve=traps()
        self.assertEqual(choose_witnesses(bank,task,reserve,'cells',seed=2),
                         choose_witnesses(bank,task,reserve,'cells',seed=6))
        self.assertEqual(choose_witnesses(bank,task,reserve,'random',seed=2),
                         choose_witnesses(bank,task,reserve,'random',seed=2))

    def test_guard_refuses_bad_parameters(self):
        bank,task,train,val,reserve=traps()
        for bad in ('wrong','',None):
            with self.assertRaises(ValueError):WitnessCertifiedPool(policy=bad)
        with self.assertRaises(ValueError):choose_witnesses(bank,task,reserve,'bad',1)
        with self.assertRaises(ValueError):choose_witnesses(bank,task,(1,1,2,3),'cells',1)

    def test_old_v17_pool_false_reuses_adversarial_operator(self):
        bank,task,train,val,reserve=traps()
        old=NeuralFamilyPool(max_experts=1)
        expert=FalseXOR();old.experts=[expert];old.fingerprints=[fingerprint(expert)]
        result=old.acquire(bank,train,val,task,seed=7,cap=1)
        self.assertEqual(result['status'],'REUSED_FROZEN_EXPERT')
        # On the previously unseen input cell (a=1,b=1), this confident answer is wrong.
        probe=next(s for s in reserve if int(bank[s,24]) and int(bank[s,29]))
        self.assertEqual(old.score(bank,(probe,),task),(0,1))

    def test_stratified_witnesses_reject_false_reuse(self):
        bank,task,train,val,reserve=traps()
        guarded=WitnessCertifiedPool(policy='cells',max_experts=1)
        e=FalseXOR();guarded.experts=[e];guarded.fingerprints=[fingerprint(e)]
        called=[]
        def ask(states,skill):
            called.extend(states)
            self.assertEqual(skill,task)
            return label_provider(states,skill)
        result=guarded.acquire_checked(bank,train,val,reserve,ask,task,seed=7,cap=1)
        self.assertEqual(result['status'],'CAPACITY_OR_AUDIT_ABSTAIN')
        self.assertEqual(len(called),8)
        self.assertTrue(set(called).isdisjoint(train+val))
        self.assertEqual(guarded.score(bank,reserve,task),(0,0))
        self.assertEqual(guarded.rejected_routes,1)
        self.assertTrue(guarded.stable())

    def test_random_sampling_can_miss_distinguishing_cell(self):
        bank,task,train,val,reserve=traps()
        bad=set(s for s in reserve if int(bank[s,24]) and int(bank[s,29]))
        seeds=[s for s in range(100) if not bad.intersection(
            choose_witnesses(bank,task,reserve,'random',seed=s))]
        # This trap uses several unsafe states, so absence need not exist;
        # choose a reduced candidate pool with exactly one state in the cell.
        subset=tuple([s for s in reserve if s not in bad][:15]+[min(bad)])
        seeds=[s for s in range(100) if min(bad) not in
            choose_witnesses(bank,task,subset,'random',seed=s)]
        self.assertTrue(seeds)
        self.assertIn(min(bad),choose_witnesses(bank,task,subset,'cells',seed=1))

    def test_coherently_dishonest_teacher_can_still_certify(self):
        bank,task,train,val,reserve=traps()
        guarded=WitnessCertifiedPool(policy='cells',max_experts=1)
        e=FalseXOR();guarded.experts=[e];guarded.fingerprints=[fingerprint(e)]
        def false_oracle(states,skill):
            with torch.no_grad():
                output=e(operator_inputs(bank,task)[torch.tensor(states)])
            return tuple(int(x) for x in output.argmax(-1))
        result=guarded.acquire_checked(bank,train,val,reserve,false_oracle,task,seed=7,cap=1)
        self.assertEqual(result['status'],'REUSED_CERTIFIED_EXPERT')
        wrong=next(s for s in reserve if int(bank[s,24]) and int(bank[s,29]))
        self.assertEqual(guarded.score(bank,(wrong,),task),(0,1))

    def test_missing_quadrant_forces_abstention(self):
        bank,task,train,val,reserve=traps()
        subset=tuple(s for s in reserve if not (int(bank[s,24])==0 and int(bank[s,29])==0))
        self.assertEqual(choose_witnesses(bank,task,subset,'cells',seed=1),())
        guarded=WitnessCertifiedPool(max_experts=1)
        e=FalseXOR();guarded.experts=[e];guarded.fingerprints=[fingerprint(e)]
        result=guarded.acquire_checked(bank,train,val,subset,label_provider,task,seed=7,cap=1)
        self.assertEqual(result['status'],'CAPACITY_OR_AUDIT_ABSTAIN')
        self.assertEqual(guarded.witness_queries,0)

    def test_heldout_overlap_rejected_without_training(self):
        bank,task,train,val,reserve=traps()
        p=WitnessCertifiedPool()
        with self.assertRaisesRegex(ValueError,'AUDIT_NOT_HELD_ASIDE'):
            p.acquire_checked(bank,train,val,tuple(train)+reserve,label_provider,task,seed=7)
        self.assertEqual(p.train_steps,0)

    def test_witness_label_provider_validation(self):
        bank,task,train,val,reserve=traps()
        p=WitnessCertifiedPool(max_experts=1)
        e=FalseXOR();p.experts=[e];p.fingerprints=[fingerprint(e)]
        with self.assertRaisesRegex(ValueError,'INVALID_WITNESS_LABELS'):
            p.acquire_checked(bank,train,val,reserve,lambda *args:(9,)*8,task,seed=4)
        self.assertNotIn(task,p.routes)

    def test_witnesses_only_include_source_training_states(self):
        src,held,tasks=partitions(DEV_SEEDS[0])
        for t in TASKS+(EXTRA_TASK,):
            spec=tasks[t]
            self.assertEqual(len(spec['witness_candidates']),24)
            self.assertFalse(set(spec['witness_candidates'])&set(held))
            self.assertFalse(set(spec['witness_candidates'])&
                             set(spec['train']+spec['validation']))

    def test_development_integration_immutability_and_costs(self):
        row=run_seed(DEV_SEEDS[0],cap=5)
        self.assertTrue(row['source_unchanged'])
        self.assertEqual(row['old_task_label_rows_replayed'],0)
        for arm,score in row['task_scores'].items():
            self.assertTrue(score['frozen_fingerprints_unchanged'])
            self.assertEqual(len(score['history']),7)
            self.assertLessEqual(score['covered'],112)
            self.assertGreaterEqual(score['correct'],0)
        self.assertGreaterEqual(row['task_scores']['v18_cell_witnesses']['witness_label_requests_including_eighth'],0)


if __name__=='__main__':unittest.main()
