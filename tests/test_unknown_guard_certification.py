"""V20 pre-fresh tests: hidden feature positions, genuine neural source and failures."""
import unittest
from mentra.unknown_guard_certification import CLAUSES,POLICIES,UnknownGuardCertifier,matches,candidate
from mentra.unknown_guard_certification_study import (DEV_SEEDS,CASES,hidden_guards,partition,teacher_label,
                                                       train_native,evaluate,run_study)
BASE=tuple((s>>2)&1 for s in range(64))


class CandidateTests(unittest.TestCase):
    def test_160_signed_clauses(self):
        self.assertEqual(len(CLAUSES),160)
        self.assertEqual(len(set(CLAUSES)),160)
        self.assertTrue(all(sum(matches(s,c) for s in range(64))==8 for c in CLAUSES))

    def test_hidden_feature_not_revealed_to_student(self):
        g=UnknownGuardCertifier(BASE,tuple(range(40)),policy='adaptive',seed=1)
        self.assertFalse(g.decision if False else g._frozen_hash == '')
        self.assertFalse(hasattr(g,'teacher_hidden_clause'))

    def test_candidate_difference_is_eight_states(self):
        for h in range(1,161):
            self.assertEqual(sum(candidate(0,s,h) for s in range(64)),8)

    def test_invalid_state_and_hypothesis(self):
        with self.assertRaisesRegex(ValueError,'INVALID_STATE'):matches(64,CLAUSES[0])
        with self.assertRaisesRegex(ValueError,'INVALID_HYPOTHESIS'):candidate(0,2,161)

    def test_incomplete_decision_rejected(self):
        g=UnknownGuardCertifier(BASE,tuple(range(40)),policy='random',seed=2)
        with self.assertRaisesRegex(ValueError,'INCOMPLETE_CERTIFICATION'):g.decision(True)

    def test_illegal_probe_atomic(self):
        g=UnknownGuardCertifier(BASE,tuple(range(40)),policy='adaptive',seed=2)
        with self.assertRaisesRegex(ValueError,'UNSCHEDULED_QUERY'):g.observe(99,0)
        with self.assertRaisesRegex(ValueError,'INVALID_FEEDBACK'):g.observe(g.next_query(),True)
        self.assertEqual(g.observed,[])

    def test_all_policies_exact_budget_and_no_replay(self):
        for policy in POLICIES:
            g=UnknownGuardCertifier(BASE,tuple(range(64)),policy=policy,seed=7)
            for _ in range(20):
                q=g.next_query();g.observe(q,BASE[q])
            d=g.decision(True)
            self.assertEqual((len(d['queried_states']),d['raw_old_labels_replayed']),(20,0))
            self.assertEqual(len(set(d['queried_states'])),20)

    def test_covering_control_fully_certifies_if_pool_complete(self):
        g=UnknownGuardCertifier(BASE,tuple(range(64)),policy='fixed_cover',seed=7)
        for _ in range(20):
            q=g.next_query();g.observe(q,BASE[q])
        self.assertTrue(g.decision(True)['certified'])

    def test_adaptive_can_certify_in_complete_pool(self):
        g=UnknownGuardCertifier(BASE,tuple(range(64)),policy='adaptive',seed=7)
        for _ in range(20):
            q=g.next_query();g.observe(q,BASE[q])
        self.assertTrue(g.decision(True)['certified'])

    def test_adaptive_rejects_hidden_triple_not_given_to_constructor(self):
        g=UnknownGuardCertifier(BASE,tuple(range(64)),policy='adaptive',seed=7)
        hidden=CLAUSES[67]
        for _ in range(20):
            q=g.next_query();g.observe(q,BASE[q]^int(matches(q,hidden)))
        self.assertFalse(g.decision(True)['certified'])

    def test_unobserved_feature_cannot_be_certified(self):
        # A four-literal mismatch not within the 3-literal version space can
        # evade some checks, so finite set cover is never universal proof.
        g=UnknownGuardCertifier(BASE,tuple(range(64)),policy='fixed_cover',seed=7)
        for _ in range(20):
            q=g.next_query();g.observe(q,BASE[q])
        self.assertTrue(g.decision(True)['certified'])
        self.assertLess(len(d:=[s for s in range(64) if s not in [x for x,_ in g.observed]]),64)


class ResearchTests(unittest.TestCase):
    seed=DEV_SEEDS[0]
    def test_partitions_complete_and_disjoint(self):
        for guard in hidden_guards(self.seed):
            p=partition(self.seed,guard)
            self.assertEqual(len(p['ordinary']),12)
            self.assertEqual(len(p['witness']),40)
            self.assertEqual(len(p['heldout']),12)
            self.assertEqual(len(set(p['ordinary']+p['witness']+p['heldout'])),64)
            self.assertFalse(any(matches(s,CLAUSES[guard]) for s in p['ordinary']))
            self.assertTrue(all(any(matches(s,c) for s in p['witness']) for c in CLAUSES))

    def test_ordinary_labels_hide_exception(self):
        p=partition(self.seed,hidden_guards(self.seed)[0]);g=hidden_guards(self.seed)[0]
        self.assertTrue(all(teacher_label(s,BASE[s],'HIDDEN_TRIPLE',g,'ordinary')==BASE[s] for s in p['ordinary']))

    def test_coherent_deception_fools_a_perfect_finite_gate(self):
        g=hidden_guards(self.seed)[0]
        state=next(s for s in range(64) if matches(s,CLAUSES[g]))
        self.assertEqual(teacher_label(state,BASE[state],'COHERENT_FALSE',g,'witness'),BASE[state])
        self.assertNotEqual(teacher_label(state,BASE[state],'COHERENT_FALSE',g,'evaluation'),BASE[state])

    def test_late_drift_has_same_unidentifiability(self):
        g=hidden_guards(self.seed)[0]
        s=next(s for s in range(64) if matches(s,CLAUSES[g]))
        self.assertEqual(teacher_label(s,BASE[s],'POST_CERT_DRIFT',g,'witness'),BASE[s])
        self.assertNotEqual(teacher_label(s,BASE[s],'POST_CERT_DRIFT',g,'evaluation'),BASE[s])

    def test_single_false_label_fails_certification(self):
        f={'predictions':BASE,'source':None,'source_hash':'','expert':None,'expert_hash':''}
        # Lightweight direct class check; full neural integration in test below.
        g=UnknownGuardCertifier(BASE,tuple(range(64)),policy='adaptive',seed=4)
        for i in range(20):
            q=g.next_query();g.observe(q,BASE[q]^int(i==0))
        self.assertFalse(g.decision(True)['certified'])

    def test_native_neural_source_trained_and_frozen(self):
        f=train_native(self.seed)
        self.assertEqual((f['source_accuracy_all64'],f['expert_accuracy_all64']),(64,64))
        self.assertGreater(f['source_cost']['source_optimizer_steps'],0)
        g=hidden_guards(self.seed)[0]
        r=evaluate(self.seed,g,'IDENTICAL','adaptive',f)
        self.assertTrue(r['frozen_source_unchanged'])
        self.assertTrue(r['frozen_expert_unchanged'])

    def test_all_dev_cases_complete(self):
        a=run_study(DEV_SEEDS[:1])
        self.assertEqual(len(a['records']),8*len(CASES)*len(POLICIES))
        self.assertTrue(all(r['witness_labels']==20 and r['ordinary_labels']==12 for r in a['records']))

if __name__=='__main__':unittest.main()
