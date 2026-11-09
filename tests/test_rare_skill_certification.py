"""V19 scoped tests — no reserved fresh seeds are used here."""
from __future__ import annotations
import unittest
from mentra.rare_skill_certification import RareSkillCertifier,guard_cell,alternative_output,POLICIES
from mentra.rare_skill_certification_study import (
    DEV_SEEDS,CASES,partitions,target_label,train_source_and_expert,evaluate_case,
    run_study)

BASE=tuple(((s & 1) ^ ((s>>2)&1)) for s in range(64))


def run_gate(policy,teacher,seed=12):
    g=RareSkillCertifier(BASE,tuple(range(24)),policy=policy,seed=seed)
    for _ in range(8):
        s=g.next_query();g.observe(s,teacher(s))
    return g


class RareSkillCertifierTests(unittest.TestCase):
    def test_guard_contexts_are_eight_cells_of_equal_size(self):
        self.assertEqual([sum(guard_cell(s)==i for s in range(64)) for i in range(8)],[8]*8)

    def test_alternative_deviates_only_in_named_context(self):
        for c in range(8):
            values=[alternative_output(0,s,c+1) for s in range(64)]
            self.assertEqual(sum(values),8)
            self.assertEqual(values[0],int(c==0))

    def test_reject_invalid_data_atomically(self):
        g=RareSkillCertifier(BASE,tuple(range(24)),policy='contrastive',seed=4)
        s=g.next_query()
        with self.assertRaisesRegex(ValueError,'INVALID_TEACHER_LABEL'):
            g.observe(s,True)
        with self.assertRaisesRegex(ValueError,'UNSCHEDULED_OR_DUPLICATE_QUERY'):
            g.observe((s+1)%24,0)
        self.assertEqual(len(g.probes),0)
        self.assertEqual(g.next_query(),s)

    def test_reject_nonbinary_neural_logits_and_duplicate_reserve(self):
        with self.assertRaisesRegex(ValueError,'INVALID_NEURAL_PREDICTION_BANK'):
            RareSkillCertifier(tuple([0]*63+[2]),tuple(range(24)),policy='uniform',seed=1)
        with self.assertRaisesRegex(ValueError,'INVALID_RESERVED_POOL'):
            RareSkillCertifier(BASE,(0,)*24,policy='uniform',seed=1)

    def test_never_decide_without_exact_eight_labels(self):
        g=RareSkillCertifier(BASE,tuple(range(24)),policy='uniform',seed=0)
        with self.assertRaisesRegex(ValueError,'INCOMPLETE_DECISION'):
            g.decide(True)
        with self.assertRaisesRegex(ValueError,'INCOMPLETE_DECISION'):
            g.selective_prediction(1,True)

    def test_all_policies_consume_exact_eight_distinct_queries(self):
        for p in POLICIES:
            g=run_gate(p,lambda s:BASE[s])
            self.assertEqual(len(g.probes),8)
            self.assertEqual(len({s for s,_ in g.probes}),8)
            self.assertIsNone(g.next_query())

    def test_false_label_forces_abstention(self):
        g=RareSkillCertifier(BASE,tuple(range(24)),policy='contrastive',seed=0)
        for i in range(8):
            s=g.next_query();g.observe(s,BASE[s] ^ int(i==0))
        d=g.decide(True)
        self.assertEqual(d['status'],'OBSERVED_COUNTEREXAMPLE_REJECTED')
        self.assertFalse(d['certified'])
        self.assertIsNone(g.selective_prediction(0,True))

    def test_one_per_context_can_certify_finite_hypothesis_family(self):
        for p in ('contrastive','structured'):
            g=RareSkillCertifier(BASE,tuple(range(64)),policy=p,seed=4)
            for _ in range(8):
                s=g.next_query();g.observe(s,BASE[s])
            self.assertEqual(set(g.decide(True)['probe_contexts']),set(range(8)))
            self.assertEqual(g.decide(True)['surviving_hypotheses'],[0])

    def test_random_unqueried_context_abstains_and_may_predict_selectively(self):
        g=run_gate('uniform',lambda s:BASE[s],seed=1)
        self.assertFalse(g.decide(True)['certified'])
        self.assertTrue(g.decide(True)['empirical_accepted_without_consensus'])
        seen=set(g.decide(True)['probe_contexts'])
        self.assertEqual(sum(g.selective_prediction(s,True) is not None for s in range(64)),8*len(seen))

    def test_strict_certification_refuses_without_ordinary_validation(self):
        g=run_gate('contrastive',lambda s:BASE[s])
        self.assertFalse(g.decide(False)['certified'])
        self.assertIsNone(g.selective_prediction(0,False))

    def test_no_raw_old_examples_saved(self):
        g=run_gate('contrastive',lambda s:BASE[s])
        self.assertEqual(g.decide(True)['raw_old_training_examples_replayed'],0)
        self.assertEqual(g.decide(True)['teacher_label_queries'],8)


class TeacherOnlyProtocolTests(unittest.TestCase):
    seed=DEV_SEEDS[0]

    def test_partition_is_disjoint_complete_and_rare_not_in_ordinary(self):
        for c in range(8):
            d=partitions(self.seed,c)
            train=d['ordinary_train']+d['ordinary_validation']
            witness=d['witness_pool'];held=d['heldout']
            self.assertEqual((len(train),len(witness),len(held)),(24,24,16))
            self.assertEqual(len(set(train+witness+held)),64)
            self.assertFalse(any(guard_cell(s)==c for s in train))
            self.assertEqual(sum(guard_cell(s)==c for s in witness),4)
            self.assertEqual(sum(guard_cell(s)==c for s in held),4)
            self.assertEqual(set(map(guard_cell,witness)),set(range(8)))

    def test_rare_teacher_can_mimic_base_during_normal_validation(self):
        d=partitions(self.seed,3)
        ordinary=d['ordinary_train']+d['ordinary_validation']
        self.assertTrue(all(target_label(s,BASE[s],'SINGLE_RARE_FLIP',3,stage='ordinary')==BASE[s]
                            for s in ordinary))
        self.assertEqual(sum(target_label(s,BASE[s],'SINGLE_RARE_FLIP',3,stage='evaluation')!=BASE[s]
                            for s in d['heldout']),4)

    def test_coherent_teacher_deception_is_not_an_accurate_truth_source(self):
        g=7;s=56
        self.assertEqual(target_label(s,0,'COHERENT_FALSE_WITNESSES',g,stage='witness'),0)
        self.assertEqual(target_label(s,0,'COHERENT_FALSE_WITNESSES',g,stage='evaluation'),1)

    def test_post_cert_change_not_predictable_from_earlier_data(self):
        s=56
        self.assertEqual(target_label(s,0,'POST_CERTIFICATION_DRIFT',7,stage='witness'),0)
        self.assertEqual(target_label(s,0,'POST_CERTIFICATION_DRIFT',7,stage='evaluation'),1)

    def test_one_bad_label_discards_valid_candidate(self):
        for policy in POLICIES:
            r=evaluate_case(self.seed,0,'ONE_FALSE_WITNESS',policy,
                            {'predictions':BASE})
            self.assertEqual(r['heldout_covered'],0)
            self.assertEqual(r['probe_queries'],8)

    def test_active_and_strong_structured_detect_all_unseen_flips(self):
        for guard in range(8):
            for policy in ('contrastive','structured'):
                r=evaluate_case(self.seed,guard,'SINGLE_RARE_FLIP',policy,{'predictions':BASE})
                self.assertEqual(r['heldout_covered'],0)
                self.assertFalse(r['certified'])
                self.assertTrue(r['queried_rare_context'])

    def test_empirical_only_can_false_certify_a_rare_alias(self):
        # This exposes the scientific difference between observing no errors
        # and proving uniqueness inside the prespecified candidate family.
        failures=[]
        for guard in range(8):
            r=evaluate_case(self.seed,guard,'SINGLE_RARE_FLIP','uniform',{'predictions':BASE})
            if r['empirical_false_certification']:
                self.assertFalse(r['certified'])
                failures.append(guard)
        self.assertGreater(len(failures),0)

    def test_neural_native_training_is_real_and_weights_are_preserved(self):
        frozen=train_source_and_expert(self.seed)
        self.assertGreater(frozen['source_cost']['source_trainable_parameters'],0)
        self.assertEqual(frozen['source_accuracy_all64'],64)
        self.assertEqual(frozen['expert_accuracy_all64'],64)
        r=evaluate_case(self.seed,4,'IDENTICAL','contrastive',frozen)
        self.assertTrue(r['certified'])
        self.assertEqual(r['heldout_correct'],16)

    def test_all_development_cases_have_matching_witness_label_budget(self):
        data=run_study(DEV_SEEDS[:1])
        self.assertEqual(len(data['records']),8*len(CASES)*len(POLICIES))
        self.assertTrue(all(r['probe_queries']==8 and r['old_task_labels_replayed']==0
                            for r in data['records']))
        self.assertEqual(data['training'][0]['expert_accuracy_all64'],64)


if __name__=='__main__':unittest.main()
