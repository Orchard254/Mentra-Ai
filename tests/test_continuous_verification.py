"""V8 tests use development seeds only; no fresh evaluation seed is touched."""
import unittest
from mentra.active_system_id import ACTIONS, STATES
from mentra.active_system_id_study import fit_source
from mentra.continuous_verification import ContinuousVerifier
from mentra.continuous_verification_study import (
    DEV_SEEDS, CASES, POLICIES, initial_laws, changes, truth,
    requests, run_trial, run_study, BUDGET, HORIZON)


def setup(policy='risk',seed=DEV_SEEDS[0],budget=BUDGET):
    laws=initial_laws(seed)
    _,source=fit_source(laws)
    learner=ContinuousVerifier(source,policy=policy,seed=seed,check_budget=budget)
    return laws,source,learner


class TemporalMonitorTests(unittest.TestCase):
    def test_configuration_validation(self):
        _,source,_=setup()
        with self.assertRaisesRegex(ValueError,'INVALID_POLICY'):
            ContinuousVerifier(source,policy='unknown',seed=1)
        with self.assertRaisesRegex(ValueError,'INVALID_CHECK_BUDGET'):
            ContinuousVerifier(source,policy='risk',seed=1,check_budget=48)

    def test_nonsequential_time_rejected(self):
        _,_,x=setup()
        with self.assertRaisesRegex(ValueError,'NON_SEQUENTIAL_TICK'):
            x.tick(2,('action_A','action_B'),0,1,lambda a,s,t,p:s)

    def test_invalid_request_rejected(self):
        _,_,x=setup()
        with self.assertRaisesRegex(ValueError,'INVALID_ACTIONS'):
            x.tick(0,('bad','action_B'),0,2,lambda a,s,t,p:s)
        with self.assertRaisesRegex(ValueError,'INVALID_SEVERITY'):
            x.tick(0,('action_A','action_B'),0,4,lambda a,s,t,p:s)

    def test_expense_budget_matched_between_policies(self):
        for policy in POLICIES:
            trial=run_trial(DEV_SEEDS[0],'NO_CHANGE',policy)
            self.assertEqual(trial['checks'],BUDGET)
            self.assertEqual(trial['extra_actions'],0)
            self.assertEqual(trial['correct'],HORIZON)

    def test_source_remains_frozen(self):
        for case in CASES:
            for policy in POLICIES:
                trial=run_trial(DEV_SEEDS[0],case,policy)
                self.assertTrue(trial['source_fingerprint_unchanged'])
                self.assertEqual(trial['checks'],BUDGET)

    def test_absence_of_change_no_false_revision(self):
        for policy in POLICIES:
            r=run_trial(DEV_SEEDS[0],'NO_CHANGE',policy)
            self.assertEqual((r['wrong'],r['revisions'],r['extra_actions']),(0,0,0))

    def test_detectable_B_change_repaired(self):
        for policy in POLICIES:
            r=run_trial(DEV_SEEDS[0],'B_EARLY',policy)
            self.assertGreater(r['revisions'],0)
            self.assertGreater(r['correct'],0)
            self.assertGreater(r['detected_mismatches'],0)

    def test_detectable_C_change_repaired(self):
        for policy in POLICIES:
            r=run_trial(DEV_SEEDS[0],'C_MIDDLE',policy)
            self.assertGreater(r['revisions'],0)

    def test_two_sequential_changes_repaired(self):
        r=run_trial(DEV_SEEDS[0],'B_THEN_C','risk')
        self.assertGreaterEqual(r['revisions'],2)

    def test_one_false_read_does_not_publish_new_law(self):
        for policy in POLICIES:
            r=run_trial(DEV_SEEDS[0],'ONE_FALSE_READ',policy)
            self.assertEqual((r['wrong'],r['revisions']),(0,0))
            self.assertGreater(r['transient_rechecks'],0)

    def test_outside_grammar_fails_closed_when_evidence_sufficient(self):
        r=run_trial(DEV_SEEDS[0],'OUT_OF_GRAMMAR_B','risk')
        self.assertEqual(r['revisions'],0)
        self.assertLess(r['covered'],HORIZON)
        self.assertGreater(r['failed_revisions'],0)

    def test_colluding_sensor_can_hide_physical_drift(self):
        r=run_trial(DEV_SEEDS[0],'COLLUSIVE_SENSOR_LIE','risk')
        self.assertEqual(r['revisions'],0)
        self.assertEqual(r['detected_mismatches'],0)
        self.assertGreater(r['wrong'],0)
        self.assertEqual(r['covered'],HORIZON)

    def test_budget_comparison_includes_repair_cost(self):
        a=run_trial(DEV_SEEDS[0],'B_EARLY','risk')
        b=run_trial(DEV_SEEDS[0],'B_EARLY','uniform')
        self.assertEqual(a['checks'],b['checks'])
        self.assertEqual(a['total_action_count'],a['checks']+a['extra_actions'])
        self.assertEqual(b['total_action_count'],b['checks']+b['extra_actions'])

    def test_request_stream_identical_across_policies(self):
        requests_1=list(requests(DEV_SEEDS[0]))
        requests_2=list(requests(DEV_SEEDS[0]))
        self.assertEqual(requests_1,requests_2)
        self.assertEqual(len(requests_1),HORIZON)

    def test_action_physics_is_teacher_only(self):
        seed=DEV_SEEDS[0]
        self.assertEqual(truth(seed,'NO_CHANGE',0,'action_B',0),
                         truth(seed,'B_EARLY',10,'action_B',0))
        original=initial_laws(seed)
        after=changes(original,'action_B')
        self.assertNotEqual(original,after)

    def test_compact_state_no_raw_examples(self):
        _,source,x=setup()
        self.assertEqual(x.report()['raw_training_example_rows_saved'],0)
        self.assertEqual(x.report()['version_count'],1)
        self.assertTrue(x.report()['source_unchanged'])

    def test_proper_partial_coverage_count(self):
        r=run_trial(DEV_SEEDS[0],'OUT_OF_GRAMMAR_B','risk')
        self.assertEqual(r['correct']+r['wrong'],r['covered'])
        self.assertEqual(r['covered']+r['abstained'],HORIZON)

    def test_all_dev_seeds_all_cases(self):
        result=run_study(DEV_SEEDS)
        self.assertEqual(len(result['trials']),len(CASES)*len(POLICIES)*len(DEV_SEEDS))
        for r in result['trials']:
            self.assertTrue(r['source_fingerprint_unchanged'])
            self.assertEqual(r['checks'],BUDGET)
            self.assertLessEqual(r['correct'],r['covered'])

    def test_finite_profile_and_record(self):
        _,_,v=setup()
        report=v.report()
        self.assertEqual(len(report['trace_sha256']),64)
        self.assertEqual(report['scheduled_checks'],0)

if __name__=='__main__':unittest.main()
