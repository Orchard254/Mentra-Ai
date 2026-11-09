"""V9 scoped tests: root-quorum bounds, explicit assumptions, V7 integration."""
from __future__ import annotations

import unittest

from mentra.evidence_quorum import EvidenceQuorum, Instrument
from mentra.evidence_quorum_study import DEV_SEEDS, CASES, POLICIES, run_trial, run_study


def portfolio(roots=('a','b','c','d','e'), costs=(1, 1, 1, 1, 1)):
    return tuple(Instrument('w'+str(i), roots[i], costs[i]) for i in range(5))


class QuorumUnitTests(unittest.TestCase):
    def test_three_survives_one_false_root(self):
        q = EvidenceQuorum(portfolio(), fault_budget=1)
        self.assertEqual(q.decode({'w0': 0, 'w1': 3, 'w2': 3}), 3)
        self.assertEqual(q.report()['sensor_reads'], 3)

    def test_five_survives_two_false_roots(self):
        q = EvidenceQuorum(portfolio(), fault_budget=2)
        self.assertEqual(q.decode({'w0': 0, 'w1': 0, 'w2': 3, 'w3': 3, 'w4': 3}), 3)
        self.assertEqual(q.report()['sensor_reads'], 5)

    def test_three_cannot_survive_two_bad_roots(self):
        q = EvidenceQuorum(portfolio(), fault_budget=1)
        self.assertEqual(q.decode({'w0': 0, 'w1': 0, 'w2': 3}), 0)
        self.assertFalse(q.report()['declared_roots_authenticated'])

    def test_five_cannot_survive_three_coordinated_roots(self):
        q = EvidenceQuorum(portfolio(), fault_budget=2)
        self.assertEqual(q.decode({'w0': 0, 'w1': 0, 'w2': 0, 'w3': 3, 'w4': 3}), 0)
        self.assertFalse(q.report()['physical_reference_authenticated'])

    def test_conflicting_readings_abstain_instead_of_guessing(self):
        q = EvidenceQuorum(portfolio(), fault_budget=2)
        self.assertIsNone(q.decode(dict(zip(q.selected_names, range(5)))))
        self.assertEqual(q.report()['conflicts'], 1)

    def test_shared_declared_root_does_not_count_twice(self):
        q = EvidenceQuorum(portfolio(roots=('a','a','b','c','d')), fault_budget=2)
        self.assertFalse(q.supported)
        self.assertEqual(len(q.selected_names), 4)
        self.assertIsNone(q.decode(dict(zip(q.selected_names, (0,0,0,0)))))
        self.assertIn('INSUFFICIENT', q.report()['status'])

    def test_cost_budget_forces_abstention(self):
        q = EvidenceQuorum(portfolio(), fault_budget=2, max_read_cost=4)
        self.assertFalse(q.supported)
        self.assertIsNone(q.decode(dict(zip(q.selected_names, (2,)*5))))

    def test_selects_lowest_cost_independent_instruments(self):
        q = EvidenceQuorum(portfolio(costs=(6, 5, 4, 1, 2)), fault_budget=1)
        self.assertEqual(q.selected_names, ('w3','w4','w2'))
        self.assertEqual(q.decode({'w3':4,'w4':4,'w2':4}), 4)
        self.assertEqual(q.report()['sensor_read_cost'], 7)

    def test_invalid_batch_does_not_spend_sensor_cost(self):
        q = EvidenceQuorum(portfolio(), fault_budget=2)
        with self.assertRaisesRegex(ValueError, 'WRONG_SELECTED_READOUTS'):
            q.decode({'w0':0})
        with self.assertRaisesRegex(ValueError, 'INVALID_THREE_BIT_STATE'):
            q.decode(dict.fromkeys(q.selected_names, 8))
        self.assertEqual(q.report()['sensor_reads'], 0)

    def test_strict_input_typing(self):
        with self.assertRaisesRegex(ValueError, 'INVALID_FAULT_BUDGET'):
            EvidenceQuorum(portfolio(), fault_budget=True)
        with self.assertRaisesRegex(ValueError, 'INVALID_INSTRUMENT'):
            Instrument('not valid','root',1)
        with self.assertRaisesRegex(ValueError, 'INVALID_READ_COST_BUDGET'):
            EvidenceQuorum(portfolio(), fault_budget=2, max_read_cost=0)


class IntegratedResearchTests(unittest.TestCase):
    seed = DEV_SEEDS[0]

    def test_honest_change_repaired_for_both_quorums(self):
        for mode in POLICIES:
            r=run_trial(self.seed,'HONEST_CHANGE',mode)
            self.assertEqual((r['two_step_correct'],r['two_step_covered']),(72,72))
            self.assertEqual(r['revision_versions'],2)
            self.assertTrue(r['frozen_source_unchanged'])

    def test_single_fault_correct_for_both(self):
        for mode in POLICIES:
            r=run_trial(self.seed,'ONE_FAULTY_ROOT',mode)
            self.assertEqual((r['two_step_correct'],r['two_step_covered']),(72,72))

    def test_two_corrupt_roots_need_five(self):
        weak=run_trial(self.seed,'TWO_FAULTY_ROOTS','three_fast')
        strong=run_trial(self.seed,'TWO_FAULTY_ROOTS','five_strong')
        self.assertLess(weak['two_step_correct'],weak['two_step_covered'])
        self.assertEqual((strong['two_step_correct'],strong['two_step_covered']),(72,72))
        self.assertGreater(strong['physical_sensor_reads'],weak['physical_sensor_reads'])

    def test_duplicate_declared_roots_fail_closed_for_five(self):
        r=run_trial(self.seed,'DECLARED_ROOT_DUPLICATE','five_strong')
        self.assertTrue(r['evidence_blocked'])
        self.assertEqual(r['two_step_covered'],0)

    def test_three_hidden_correlated_fail_with_five(self):
        r=run_trial(self.seed,'HIDDEN_CORRELATED_ROOT','five_strong')
        self.assertGreater(r['two_step_covered']-r['two_step_correct'],0)
        self.assertFalse(r['quorum']['declared_roots_authenticated'])

    def test_complete_corruption_fails_confidently(self):
        r=run_trial(self.seed,'ALL_SENSORS_COLLUSIVE','five_strong')
        self.assertGreater(r['two_step_covered']-r['two_step_correct'],0)

    def test_conflicting_readouts_abstain(self):
        r=run_trial(self.seed,'CONTRADICTORY_READOUTS','five_strong')
        self.assertTrue(r['evidence_blocked'])
        self.assertEqual(r['two_step_covered'],0)

    def test_outside_grammar_preserves_unaffected_skills(self):
        r=run_trial(self.seed,'OUT_OF_GRAMMAR_CHANGE','five_strong')
        self.assertEqual((r['unaffected_correct'],r['unaffected_covered']),(16,16))
        self.assertEqual((r['two_step_correct'],r['two_step_covered']),(32,32))
        self.assertEqual(r['learner_phase'],'OUTSIDE_GRAMMAR_ABSTAIN')

    def test_change_after_verification_still_fails(self):
        r=run_trial(self.seed,'AFTER_VERIFICATION_DRIFT','five_strong')
        self.assertEqual(r['two_step_covered'],72)
        self.assertGreater(r['two_step_covered']-r['two_step_correct'],0)

    def test_entire_dev_matrix_no_old_examples_replayed(self):
        study=run_study(DEV_SEEDS)
        self.assertEqual(len(study['trials']),3*len(CASES)*len(POLICIES))
        self.assertTrue(all(row['old_training_examples_replayed']==0 for row in study['trials']))
        self.assertTrue(all(row['frozen_source_unchanged'] for row in study['trials']))


if __name__=='__main__':
    unittest.main()
