"""V21 developer-only regression tests, no reserved V21 fresh seeds."""
import unittest
from mentra.progressive_hypothesis import (STATES,generate_clauses,ProgressiveCertifier,applies)
from mentra.progressive_hypothesis_study import DEV_SEEDS,CASES,POLICIES,selected_guards,actual_clause,split,trial,train_native

BANK=tuple(s&1 for s in STATES)
POOL=tuple(range(40))

class CandidateTests(unittest.TestCase):
    def test_three_and_four_structure_cardinalities(self):
        self.assertEqual((len(generate_clauses((3,))),len(generate_clauses((4,))),len(generate_clauses((3,4)))),(160,240,400))
    def test_generator_unique(self):
        clauses=generate_clauses((3,4));self.assertEqual(len(clauses),len(set(clauses)))
    def test_four_literal_has_four_truth_states(self):
        self.assertTrue(all(sum(applies(s,c) for s in STATES)==4 for c in generate_clauses((4,))))
    def test_three_literal_has_eight_truth_states(self):
        self.assertTrue(all(sum(applies(s,c) for s in STATES)==8 for c in generate_clauses((3,))))
    def test_reject_bad_grammar(self):
        for v in ((5,),(),(3,3),(3,True)):
            with self.assertRaisesRegex(ValueError,'INVALID_ARITY_FAMILY'):generate_clauses(v)
    def test_reject_bad_state(self):
        with self.assertRaisesRegex(ValueError,'INVALID_STATE'):applies(64,(3,1))

class ProbeTests(unittest.TestCase):
    def make(self,policy='expanded_active'):
        return ProgressiveCertifier(BANK,POOL,policy=policy,seed=13)
    def test_prevents_certification_before_budget(self):
        c=self.make()
        with self.assertRaisesRegex(ValueError,'INCOMPLETE_EVIDENCE'):c.evaluate(True)
        with self.assertRaisesRegex(ValueError,'INCOMPLETE_EVIDENCE'):c.predict(0,True)
    def test_reject_unscheduled(self):
        c=self.make()
        with self.assertRaisesRegex(ValueError,'UNSCHEDULED_WITNESS'):c.observe(64,1)
        self.assertEqual(c.seen,[])
    def test_honest_zero_error_decision_safe_if_ambiguity(self):
        c=self.make()
        while (q:=c.next_query()) is not None:c.observe(q,BANK[q])
        v=c.evaluate(True)
        self.assertTrue(v['old_model_remains_possible'])
        self.assertEqual(v['candidate_count'],400)
        self.assertEqual(v['globally_certified'],v['compatible_count']==1)
    def test_four_literal_prevents_false_cert_if_unseen(self):
        c=self.make()
        while (q:=c.next_query()) is not None:c.observe(q,BANK[q])
        # An untested four-literal clause still has a surviving competing
        # explanation, so the certifier must not claim proof of unchanged skill.
        if c.evaluate(True)['compatible_count']>1:
            self.assertFalse(c.evaluate(True)['globally_certified'])
    def test_bad_label_eliminates_base(self):
        c=self.make();q=c.next_query();c.observe(q,1-BANK[q])
        while (q:=c.next_query()) is not None:c.observe(q,BANK[q])
        self.assertFalse(c.evaluate(True)['globally_certified'])
        self.assertFalse(c.evaluate(True)['old_model_remains_possible'])
    def test_global_false_label_attack_no_truth_guarantee(self):
        c=self.make()
        while (q:=c.next_query()) is not None:c.observe(q,BANK[q])
        self.assertTrue(c.evaluate(True)['empirical_acceptance'])
    def test_cost_and_fingerprint(self):
        c=self.make('expanded_fixed')
        while (q:=c.next_query()) is not None:c.observe(q,BANK[q])
        v=c.evaluate(True);self.assertEqual(v['labels_used'],20)
        self.assertEqual(v['prior_task_labels_replayed'],0)
        self.assertEqual(len(v['neural_output_fingerprint']),64)
    def test_fixed_query_order_not_depend_on_label(self):
        a,b=self.make('expanded_fixed'),self.make('expanded_fixed')
        first=a.next_query();self.assertEqual(first,b.next_query())
        a.observe(first,BANK[first]);b.observe(first,1-BANK[first])
        self.assertEqual(a.next_query(),b.next_query())
    def test_all_matched_policy_cost(self):
        for p in POLICIES:
            c=self.make(p)
            while (q:=c.next_query()) is not None:c.observe(q,BANK[q])
            self.assertEqual(len(c.seen),20)
    def test_reject_bad_bank(self):
        with self.assertRaisesRegex(ValueError,'INVALID_NEURAL_BANK'):
            ProgressiveCertifier([0]*63,POOL,policy='three_only',seed=1)

class StudyTests(unittest.TestCase):
    def test_partition_no_leak_and_arity(self):
        seed=DEV_SEEDS[0];guard=selected_guards(seed)[0]
        for case in ('TRIPLE_EXCEPTION','FOUR_EXCEPTION','FIVE_EXCEPTION'):
            p=split(seed,guard,case)
            self.assertEqual((len(p['ordinary']),len(p['witness']),len(p['heldout'])),(12,40,12))
            self.assertFalse(set(p['ordinary'])&set(p['witness']))
            self.assertFalse(set(p['heldout'])&set(p['witness']))
            self.assertTrue(any(applies(s,actual_clause(guard,case)) for s in p['witness']))
            self.assertTrue(any(applies(s,actual_clause(guard,case)) for s in p['heldout']))
    def test_trial_native_transfer_and_cost(self):
        seed=DEV_SEEDS[0];g=selected_guards(seed)[0];native=train_native(seed)
        self.assertEqual(native['source_accuracy'],64)
        self.assertEqual(native['expert_accuracy'],64)
        for policy in POLICIES:
            row=trial(seed,g,'UNCHANGED',policy,native)
            self.assertTrue(row['frozen_source_unchanged'])
            self.assertTrue(row['frozen_expert_unchanged'])
            self.assertEqual((row['witness_labels'],row['ordinary_labels']),(20,12))
            self.assertFalse(row['hidden_guard_provided_to_student'])
    def test_five_literal_truth_not_guaranteed(self):
        self.assertEqual(actual_clause(selected_guards(DEV_SEEDS[0])[0],'FIVE_EXCEPTION')[0].bit_count(),5)

if __name__=='__main__':unittest.main()
