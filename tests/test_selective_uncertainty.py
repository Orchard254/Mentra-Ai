"""V22: development-only tests, deliberately never references reserved fresh seeds."""
from __future__ import annotations
import unittest
from mentra.selective_uncertainty import SelectiveUncertainty, CLAUSES, FLIPS, POLICIES, STATES
from mentra.selective_uncertainty_study import (DEV_SEEDS, CASES, selected_guards,
    physical_clause, split, label, train_native, trial)
from mentra.progressive_hypothesis import applies


def new(policy='target_active'):
    return SelectiveUncertainty(tuple(s&1 for s in STATES),tuple(range(40)),
                                tuple(range(40,52)),policy=policy,seed=7)

def truth_fill(learner, flip_at=None):
    for i in range(learner.budget):
        q=learner.next_query()
        learner.observe(q,learner.bank[q]^int(i==flip_at))
    return learner

class SelectiveUncertaintyTests(unittest.TestCase):
    def test_known_finite_grammar_and_policy_budget(self):
        self.assertEqual(len(CLAUSES),400)
        self.assertEqual(len(POLICIES),4)
        self.assertEqual(new().budget,20)

    def test_no_oracle_guards_or_request_labels_in_interface(self):
        r=truth_fill(new()).report(True)
        self.assertFalse(r['teacher_guard_seen'])
        self.assertEqual(r['labels_of_deployment_requests_seen'],0)
        self.assertEqual(r['unlabeled_deployment_request_inputs_seen'],12)

    def test_matched_query_count_for_every_policy(self):
        for p in POLICIES:
            g=truth_fill(new(p))
            self.assertEqual((len(g.answers),g.report(True)['questions']),(20,20))
            self.assertEqual(len({s for s,_ in g.answers}),20)

    def test_fixed_order_is_not_label_conditioned(self):
        a=new('target_fixed');b=new('target_fixed')
        for _ in range(20):
            qa=a.next_query();qb=b.next_query()
            self.assertEqual(qa,qb)
            a.observe(qa,a.bank[qa]);b.observe(qb,1-b.bank[qb])

    def test_adaptive_and_fixed_agree_when_all_unchanged(self):
        a=truth_fill(new('target_active'));b=truth_fill(new('target_fixed'))
        self.assertEqual([s for s,_ in a.answers],[s for s,_ in b.answers])
        self.assertEqual(a.report(True)['selectively_covered'],b.report(True)['selectively_covered'])

    def test_one_corrupt_teacher_label_disables_old_reuse(self):
        g=truth_fill(new(),flip_at=0)
        self.assertFalse(g.report(True)['old_skill_possible'])
        self.assertTrue(all(g.predict(s,True) is None for s in g.requests))

    def test_failed_ordinary_gate_refuses_all(self):
        g=truth_fill(new())
        self.assertEqual(g.report(False)['selectively_covered'],0)
        self.assertTrue(all(g.predict(s,False) is None for s in g.requests))

    def test_incomplete_evidence_refused(self):
        with self.assertRaisesRegex(ValueError,'INCOMPLETE_EVIDENCE'):
            new().report(True)
        with self.assertRaisesRegex(ValueError,'INCOMPLETE_EVIDENCE'):
            new().predict(41,True)

    def test_unknown_request_refused(self):
        with self.assertRaisesRegex(ValueError,'NOT_A_DECLARED_REQUEST'):
            truth_fill(new()).predict(1,True)

    def test_invalid_bank_refused(self):
        with self.assertRaisesRegex(ValueError,'INVALID_NEURAL_BANK'):
            SelectiveUncertainty(tuple([True]*64),tuple(range(40)),tuple(range(40,52)),policy='random',seed=1)

    def test_overlap_refused(self):
        with self.assertRaisesRegex(ValueError,'INVALID_OR_OVERLAPPING_REQUESTS'):
            SelectiveUncertainty(tuple([0]*64),tuple(range(40)),tuple(range(39,51)),policy='random',seed=1)

    def test_duplicate_or_over_budget_refused(self):
        g=new();q=g.next_query();g.observe(q,g.bank[q])
        with self.assertRaisesRegex(ValueError,'UNSCHEDULED_OR_OVER_BUDGET_PROBE'):
            g.observe(q,g.bank[q])

    def test_invalid_teacher_label_rejected_before_spend(self):
        g=new();q=g.next_query()
        with self.assertRaisesRegex(ValueError,'INVALID_TEACHER_LABEL'):
            g.observe(q,True)
        self.assertEqual(len(g.answers),0)

    def test_partition_disjoint_teacher_hidden_and_full_lengths(self):
        sd=DEV_SEEDS[0];guard=selected_guards(sd)[0]
        for case in CASES:
            part=split(sd,guard,case)
            self.assertEqual((len(part['ordinary']),len(part['witness']),len(part['requests'])),(12,40,12))
            self.assertEqual(len(set(part['ordinary']+part['witness']+part['requests'])),64)

    def test_out_of_class_five_literal_control_is_not_in_grammar(self):
        sd=DEV_SEEDS[0];g=selected_guards(sd)[0]
        self.assertEqual(physical_clause(g,'FIVE_EXCEPTION')[0].bit_count(),5)
        self.assertNotIn(physical_clause(g,'FIVE_EXCEPTION'),CLAUSES)

    def test_boolean_label_covers_all_case_phases(self):
        sd=DEV_SEEDS[0];g=selected_guards(sd)[0];bank=tuple(s&1 for s in STATES)
        for case in CASES:
            self.assertTrue(all(label(bank,s,case,g,'evaluation') in (0,1) for s in STATES))

    def test_neural_training_on_development_seed_and_freeze(self):
        sd=DEV_SEEDS[1];frozen=train_native(sd)
        self.assertEqual(frozen['source_accuracy'],64)
        self.assertEqual(frozen['expert_accuracy'],64)
        g=selected_guards(sd)[0]
        a=trial(sd,g,'UNCHANGED','target_active',frozen)
        b=trial(sd,g,'UNCHANGED','target_fixed',frozen)
        self.assertTrue(a['source_unchanged'] and a['expert_unchanged'])
        self.assertEqual((a['correct'],a['covered']),(b['correct'],b['covered']))
        self.assertEqual(a['wrong'],0)

    def test_targeted_cover_on_development_case_beats_global(self):
        sd=DEV_SEEDS[0];g=selected_guards(sd)[0]
        p=split(sd,g,'UNCHANGED')
        bank=tuple(s&1 for s in STATES)
        a=SelectiveUncertainty(bank,p['witness'],p['requests'],policy='target_active',seed=1)
        b=SelectiveUncertainty(bank,p['witness'],p['requests'],policy='global_active',seed=1)
        truth_fill(a);truth_fill(b)
        self.assertGreater(a.report(True)['selectively_covered'],b.report(True)['selectively_covered'])

if __name__=='__main__':unittest.main()
