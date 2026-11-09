"""V7 tests on developmental seeds only; fresh seeds never invoked here."""
import unittest
from mentra.active_system_id import ACTIONS, STATES
from mentra.active_system_id_study import fit_source
from mentra.online_concept_revision import OnlineConceptRevision
from mentra.online_concept_revision_study import (
    DEV_SEEDS, CASES, POLICIES, initial_laws, changed_laws, physical,
    resolve, run_trial, run_study)


def start(seed=DEV_SEEDS[0], strategy='active'):
    laws = initial_laws(seed)
    _, source = fit_source(laws)
    return laws, source, OnlineConceptRevision(source, strategy=strategy, seed=seed)


def detect_action(monitor, laws, changed):
    for _ in range(24):
        q = monitor.monitoring_query()
        if q is None:
            break
        a, s = q
        monitor.observe_monitor(a, s, physical(changed, a, s))
        if monitor.phase != 'MONITORING':
            return q
    return None


class OnlineRevisionTests(unittest.TestCase):
    def test_known_action_model_survives_without_retraining(self):
        laws, source, monitor = start()
        before = source.fingerprint
        for act in ACTIONS:
            for state in STATES:
                self.assertEqual(monitor.predict(act, state), physical(laws, act, state))
        self.assertEqual(source.fingerprint, before)
        self.assertFalse(monitor.report()['original_source_retrained'])

    def test_strategy_is_reproducible(self):
        a = start(strategy='active')[2]
        b = start(strategy='active')[2]
        self.assertEqual(a.monitoring_query(), b.monitoring_query())
        x = start(strategy='random')[2]
        y = start(strategy='random')[2]
        self.assertEqual(x.monitoring_query(), y.monitoring_query())

    def test_first_contradiction_immediately_quarantines_only_affected_action(self):
        laws, source, m = start()
        new = changed_laws(laws, 'action_B')
        q = detect_action(m, laws, new)
        self.assertIsNotNone(q)
        self.assertEqual(m.phase, 'CONFIRMING')
        self.assertIsNone(m.predict('action_B', 0))
        self.assertIsNone(m.predict_sequence(('action_A', 'action_B'), 0))
        self.assertEqual(m.predict('action_A', 0), source.predict('action_A', 0))
        self.assertEqual(m.predict_sequence(('action_A', 'action_C'), 1),
                         source.predict('action_C', source.predict('action_A', 1)))

    def test_repair_requires_both_confirmation_and_disjoint_audits(self):
        laws, source, m = start()
        new = changed_laws(laws, 'action_B')
        detect_action(m, laws, new)
        act, st = m.confirmation_query()
        for _ in range(2):
            m.observe_confirmation(act, st, physical(new, act, st))
        self.assertEqual(m.phase, 'REVISING')
        self.assertIsNone(m.predict('action_B', 0))
        # Fit only fresh data, not old source history.
        while m.phase == 'REVISING':
            if m.ready_to_audit():
                break
            query = m.revision_query()
            self.assertIsNotNone(query)
            a, state = query
            m.observe_revision(a, state, physical(new, a, state))
        self.assertEqual(m.phase, 'AUDITING')
        self.assertEqual(set(m._audit_states) & m._revised_seen, set())
        self.assertIsNone(m.predict('action_B', 0))
        for _ in range(2):
            a, state = m.audit_query()
            m.observe_audit(a, state, physical(new, a, state))
        self.assertEqual(m.phase, 'MONITORING')
        self.assertEqual(len(m.versions), 2)
        self.assertEqual(source.fingerprint, m.source_fingerprint)
        for action in ACTIONS:
            for state in STATES:
                self.assertEqual(m.predict(action, state), physical(new, action, state))

    def test_audit_contradiction_blocks_revision_and_dependent_sequences(self):
        laws, source, m = start()
        new = changed_laws(laws, 'action_B')
        detect_action(m, laws, new)
        while m.phase in ('CONFIRMING', 'REVISING'):
            if m.phase == 'CONFIRMING':
                a, st = m.confirmation_query()
                m.observe_confirmation(a, st, physical(new, a, st))
            else:
                if m.ready_to_audit():
                    break
                a, st = m.revision_query()
                m.observe_revision(a, st, physical(new, a, st))
        self.assertEqual(m.phase, 'AUDITING')
        a, st = m.audit_query()
        self.assertFalse(m.observe_audit(a, st, physical(new, a, st) ^ 1))
        self.assertEqual(m.phase, 'AUDIT_CONTRADICTION_ABSTAIN')
        self.assertEqual(len(m.versions), 1)
        self.assertIsNone(m.predict(a, st))
        self.assertEqual(m.predict('action_A', st), source.predict('action_A', st))

    def test_no_change_has_no_false_revision(self):
        r = run_trial(DEV_SEEDS[0], 'NO_CHANGE', 'active')
        self.assertEqual(r['version_count'], 1)
        self.assertIsNone(r['detected_at_cost'])
        self.assertEqual((r['two_correct'], r['two_covered']), (72, 72))

    def test_conditional_change_B_repaired_in_development(self):
        for seed in DEV_SEEDS:
            r = run_trial(seed, 'PERSISTENT_CHANGE_B', 'active')
            self.assertEqual((r['two_correct'], r['two_covered']), (72, 72))
            self.assertEqual(r['version_count'], 2)
            self.assertEqual(r['heldaside_audits'], 2)
            self.assertTrue(r['source_unchanged'])

    def test_conditional_change_C_repaired_in_development(self):
        for seed in DEV_SEEDS:
            r = run_trial(seed, 'PERSISTENT_CHANGE_C', 'active')
            self.assertEqual((r['two_correct'], r['two_covered']), (72, 72))
            self.assertEqual(r['version_count'], 2)

    def test_transient_glitch_is_suspected_before_revalidation(self):
        laws, _, m = start()
        act, state = m.monitoring_query()
        m.observe_monitor(act, state, physical(laws, act, state) ^ 1)
        self.assertEqual(m.phase, 'CONFIRMING')
        self.assertIsNone(m.predict(act, state))
        for _ in range(2):
            a, st = m.confirmation_query()
            m.observe_confirmation(a, st, physical(laws, a, st))
        self.assertEqual(m.phase, 'REVALIDATING')
        self.assertIsNone(m.predict(act, state))
        for _ in range(2):
            a, st = m.revalidation_query()
            m.observe_revalidation(a, st, physical(laws, a, st))
        self.assertEqual(m.phase, 'MONITORING')
        self.assertEqual(m.false_alarms, 1)
        self.assertEqual(len(m.versions), 1)

    def test_confirmation_disagreement_requires_abstention(self):
        laws, _, m = start()
        a, st = m.monitoring_query()
        orig = physical(laws, a, st)
        m.observe_monitor(a, st, orig ^ 1)
        m.observe_confirmation(a, st, orig)
        m.observe_confirmation(a, st, orig ^ 1)
        self.assertEqual(m.phase, 'INCONCLUSIVE_ABSTAIN')
        self.assertIsNone(m.predict(a, st))

    def test_outside_grammar_refuses_and_preserves_unaffected(self):
        r = run_trial(DEV_SEEDS[0], 'OUTSIDE_GRAMMAR_B', 'active')
        self.assertEqual(r['status'], 'OUTSIDE_GRAMMAR_ABSTAIN')
        self.assertEqual((r['one_correct'], r['one_covered']), (16, 16))
        self.assertEqual((r['two_correct'], r['two_covered']), (32, 32))

    def test_unobserved_post_monitor_change_remains_real_failure(self):
        r = run_trial(DEV_SEEDS[0], 'LATE_UNOBSERVED_DRIFT', 'active')
        self.assertEqual(r['status'], 'MONITORING')
        self.assertEqual(r['two_covered'], 72)
        self.assertLess(r['two_correct'], 72)

    def test_multiple_sequential_revisions_keep_original_source_immutable(self):
        laws, source, m = start()
        new_b = changed_laws(laws, 'action_B')
        self.assertIsNotNone(detect_action(m, laws, new_b))
        resolve(m, new_b, 'NORMAL')
        self.assertEqual(len(m.versions), 2)
        new_c = changed_laws(new_b, 'action_C')
        self.assertIsNotNone(detect_action(m, new_b, new_c))
        resolve(m, new_c, 'NORMAL')
        self.assertEqual(len(m.versions), 3)
        for a in ACTIONS:
            for st in STATES:
                self.assertEqual(m.predict(a, st), physical(new_c, a, st))
        self.assertEqual(source.fingerprint, m.source_fingerprint)

    def test_rejects_unsafe_observations_without_mutation(self):
        _, _, m = start()
        q = m.monitoring_query()
        with self.assertRaisesRegex(ValueError, 'UNSCHEDULED_MONITOR_QUERY'):
            m.observe_monitor('invalid', 0, 0)
        with self.assertRaisesRegex(ValueError, 'INVALID_THREE_BIT_STATE'):
            m.observe_monitor(*q, 8)
        self.assertEqual(m.monitor_queries, 0)
        self.assertEqual(m.cost, 0)

    def test_invalid_costs_refused(self):
        _, source, _ = start()
        with self.assertRaisesRegex(ValueError, 'POSITIVE_COSTS'):
            OnlineConceptRevision(source, costs=(0, 1, 2))
        with self.assertRaisesRegex(ValueError, 'INVALID_MONITOR_STRATEGY'):
            OnlineConceptRevision(source, strategy='future_truth')

    def test_old_example_histories_never_replayed(self):
        for case in CASES:
            r = run_trial(DEV_SEEDS[0], case, 'active')
            self.assertEqual(r['raw_example_histories_saved'], 0)
            self.assertFalse(r['original_source_retrained'])
            self.assertTrue(r['source_unchanged'])

    def test_both_monitoring_policies_budgeted_on_same_cost_cap(self):
        for policy in POLICIES:
            for case in CASES:
                r = run_trial(DEV_SEEDS[0], case, policy)
                self.assertLessEqual(r['monitor_action_cost'], 30)

    def test_full_development_grid_records_all_cases(self):
        r = run_study(DEV_SEEDS)
        self.assertEqual(len(r['trials']), 3 * len(CASES) * len(POLICIES))
        self.assertEqual(len(r['summary']), len(CASES))


if __name__ == '__main__':
    unittest.main()
