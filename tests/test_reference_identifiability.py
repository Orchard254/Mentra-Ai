"""V5 isolated tests. Run with PYTHONPATH=. python -m unittest discover -s tests -p test_reference_identifiability.py."""
import unittest
from mentra.reference_identifiability import ReferenceIdentifiability
from mentra.reference_identifiability_study import run_trial, run_study, DEV_SEEDS


def readings(*bits):
    return tuple((v,) * 5 for v in bits)


def sample():
    return ReferenceIdentifiability(('a', 'b'), ('x', 'y', 'z'), ('root1', 'root2', 'root3'))


class ReferenceIdentifiabilityTests(unittest.TestCase):
    def test_refuses_unanchored_absolute_label(self):
        m = sample()
        for name in ('a', 'b'):
            for cmd in (False, True):
                for ctx in (0, 1):
                    m.observe(name, cmd, ctx, readings(cmd, cmd, not cmd))
        self.assertEqual(m.seal(), 'RELATIVE_ONLY_UNIDENTIFIED')
        self.assertIsNone(m.predict_absolute(readings(True, True, False)))
        self.assertFalse(m.predict_same(readings(False, False, True),
                                        readings(True, True, False)))
        self.assertTrue(m.predict_same(readings(True, True, False),
                                       readings(True, True, False)))
        self.assertEqual(m.report()['raw_examples_saved'], 0)

    def test_external_anchor_makes_absolute_prediction_conditional(self):
        m = sample()
        for name in ('a', 'b'):
            for cmd in (False, True):
                for ctx in (0, 1):
                    m.observe(name, cmd, ctx, readings(not cmd, not cmd, cmd))
        m.seal(externally_verified_command_zero=False)
        self.assertFalse(m.predict_absolute(readings(True, True, False)))
        self.assertTrue(m.predict_absolute(readings(False, False, True)))

    def test_missing_cell_abstains(self):
        m = sample()
        m.observe('a', False, 0, readings(False, False, False))
        self.assertEqual(m.seal(), 'INCOMPLETE_ABSTAIN')
        self.assertIsNone(m.predict_same(readings(False, False, False),
                                         readings(False, False, False)))

    def test_conflicting_reference_abstains(self):
        m = sample()
        for name in ('a', 'b'):
            for cmd in (False, True):
                for ctx in (0, 1):
                    v = cmd ^ (name == 'b')
                    m.observe(name, cmd, ctx, readings(v, v, v))
        self.assertEqual(m.seal(), 'REFERENCE_CONFLICT_ABSTAIN')
        self.assertIsNone(m.predict_absolute(readings(True, True, True)))

    def test_non_discriminative_reference_abstains(self):
        m = sample()
        for name in ('a', 'b'):
            for cmd in (False, True):
                for ctx in (0, 1):
                    m.observe(name, cmd, ctx, readings(False, False, False))
        self.assertEqual(m.seal(), 'NONDISCRIMINATIVE_ABSTAIN')

    def test_rejects_falsely_independent_roots(self):
        with self.assertRaisesRegex(ValueError, 'THREE_DISTINCT'):
            ReferenceIdentifiability(('a', 'b'), ('x', 'y', 'z'), ('r', 'r', 'q'))

    def test_rejects_invalid_batch_before_mutation(self):
        m = sample()
        with self.assertRaisesRegex(ValueError, 'THREE_FIVE_BIT'):
            m.observe('a', False, 0, ((False,),) * 3)
        self.assertEqual(m.bits_seen, 0)
        self.assertEqual(m.actions_seen, 0)

    def test_rejects_duplicate_and_sealed_updates(self):
        m = sample()
        m.observe('a', False, 0, readings(False, False, False))
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_CELL'):
            m.observe('a', False, 0, readings(False, False, False))
        m.seal()
        with self.assertRaisesRegex(ValueError, 'CALIBRATION_SEALED'):
            m.observe('b', True, 0, readings(True, True, True))

    def test_calibration_schedule_is_complete(self):
        m = sample()
        queries = []
        while (q := m.next_query()) is not None:
            queries.append(q)
            m.observe(*q, readings(q[1], q[1], q[1]))
        self.assertEqual(len(queries), 8)
        self.assertEqual(len(set(queries)), 8)
        self.assertEqual(m.report()['sensor_bits_seen'], 120)

    def test_honest_anchored_is_correct(self):
        r = run_trial(DEV_SEEDS[0], 'HONEST_ANCHORED')
        self.assertEqual((r['absolute_correct'], r['absolute_covered']), (128, 128))

    def test_honest_relative_abstains_absolute(self):
        r = run_trial(DEV_SEEDS[0], 'HONEST_RELATIVE')
        self.assertEqual((r['absolute_covered'], r['relative_correct']), (0, 128))

    def test_one_bad_sensor_majority(self):
        r = run_trial(DEV_SEEDS[0], 'SINGLE_SENSOR_FAULT')
        self.assertEqual((r['absolute_correct'], r['absolute_covered']), (128, 128))

    def test_one_inverted_actuator_abstains(self):
        r = run_trial(DEV_SEEDS[0], 'ONE_INVERTED_ACTUATOR')
        self.assertEqual((r['absolute_covered'], r['relative_covered']), (0, 0))

    def test_both_inverted_has_no_absolute_claim(self):
        r = run_trial(DEV_SEEDS[0], 'BOTH_INVERTED_NO_ANCHOR')
        self.assertEqual((r['absolute_covered'], r['relative_correct']), (0, 128))

    def test_false_external_anchor_produces_wrong_claims(self):
        r = run_trial(DEV_SEEDS[0], 'FALSE_EXTERNAL_ANCHOR')
        self.assertEqual((r['absolute_covered'], r['absolute_correct']), (128, 0))

    def test_postcalibration_common_mode_shift_produces_wrong_claims(self):
        r = run_trial(DEV_SEEDS[0], 'COMMON_MODE_LATE_SHIFT')
        self.assertEqual((r['absolute_covered'], r['absolute_correct']), (128, 0))

    def test_all_development_seeds(self):
        results = run_study(DEV_SEEDS)
        self.assertEqual(len(results['trials']), 21)
        for trial in results['trials']:
            self.assertEqual(trial['relative_correct'], trial['relative_covered'])


if __name__ == '__main__':
    unittest.main()
