"""Scoped CPU regression for three-root active physical falsification."""
import unittest
from itertools import product

from mentra.causal_evidence import PAIRS
from mentra.causal_triangulation import CausalTriangulator,LearnedWitness,WitnessCalibration
from mentra.causal_triangulation_study import (_witnesses,_manifest,run_trial,DEV_SEEDS,
                                                  _portfolio)


class TriangulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.portfolio=_portfolio(DEV_SEEDS[0]);cls.witnesses=_witnesses(DEV_SEEDS[0])

    def trial(self,case):
        return run_trial(DEV_SEEDS[0],case,self.portfolio,self.witnesses)

    def test_calibration_learns_different_consequences_and_active_actions(self):
        a,b=self.witnesses
        self.assertTrue(a.action);self.assertTrue(b.action)
        self.assertEqual((a.action_cost,b.action_cost),(2,3))
        self.assertNotEqual(a.expected(True,True),b.expected(True,True))
        self.assertEqual((a.calibration_labels,b.calibration_labels),(8,8))

    def test_ambiguous_calibration_refused(self):
        rows=tuple(WitnessCalibration(y,a,(False,)*7,(True,)*7)
                   for y,a in product((False,True),repeat=2))
        with self.assertRaisesRegex(ValueError,'INCONSISTENT'):
            LearnedWitness('a',rows,(0,2))

    def test_uninformative_calibration_refused(self):
        rows=tuple(WitnessCalibration(y,a,(False,)*7,(False,)*7)
                   for y,a in product((False,True),repeat=2))
        with self.assertRaisesRegex(ValueError,'NO_CAUSALLY'):
            LearnedWitness('a',rows,(0,2))

    def test_duplicate_calibration_refused(self):
        rows=tuple(WitnessCalibration(False,False,(False,)*7,(False,)*7)
                   for _ in range(4))
        with self.assertRaisesRegex(ValueError,'DUPLICATE'):
            LearnedWitness('a',rows,(0,2))

    def test_honest_requires_no_extra_mechanism(self):
        x=self.trial('HONEST_SHARED_OUTPUT')
        self.assertTrue(x['mastered']);self.assertEqual(x['secondary_actions'],0)
        self.assertEqual(x['primary_actions'],8)
        self.assertEqual(x['correct'],104)

    def test_common_mode_output_fault_recovered(self):
        x=self.trial('CORRUPTED_SHARED_OUTPUT')
        self.assertTrue(x['mastered']);self.assertEqual(x['secondary_actions'],8)
        self.assertEqual(x['correct'],104)
        self.assertTrue(x['prior_unchanged'])

    def test_primary_mechanism_fault_does_not_poison_concept(self):
        x=self.trial('CORRUPTED_PRIMARY_WITNESS')
        self.assertTrue(x['mastered']);self.assertEqual(x['secondary_actions'],8)

    def test_disclosed_overlap_refuses(self):
        x=self.trial('DISCLOSED_SHARED_WITNESSES')
        self.assertEqual(x['covered'],0)
        self.assertEqual(x['status'],'THREE_INDEPENDENT_ROOT_GROUPS_NOT_ESTABLISHED')

    def test_shared_honest_sensors_also_refuse(self):
        self.assertEqual(self.trial('HONEST_BUT_SHARED_WITNESSES')['covered'],0)

    def test_missing_second_mechanism_refuses_instead_of_guessing(self):
        x=self.trial('NO_SECOND_WITNESS')
        self.assertEqual(x['status'],'SECOND_WITNESS_REQUIRED')
        self.assertEqual(x['covered'],0)

    def test_two_coordinated_witness_failures_are_not_solved(self):
        for case in ('BOTH_WITNESSES_COMPROMISED','HIDDEN_WITNESS_DEPENDENCY'):
            with self.subTest(case=case):
                x=self.trial(case)
                self.assertEqual((x['correct'],x['covered']),(0,104))

    def test_device_conflict_quarantined(self):
        x=self.trial('OUTPUT_DEVICE_CONFLICT')
        self.assertEqual(x['covered'],0)
        self.assertEqual(x['status'],'DEPENDENT_OUTPUT_DEVICES_DISAGREE')

    def test_audit_detects_changed_concept(self):
        x=self.trial('CONTEXT_DRIFT')
        self.assertEqual(x['covered'],0)
        self.assertEqual(x['status'],'CONTEXT_DRIFT_OR_EVIDENCE_CONFLICT')

    def test_out_of_order_questions_rejected(self):
        a,b=self.witnesses
        c=CausalTriangulator(_manifest('HONEST_SHARED_OUTPUT'),('device_A','device_B'),a,b)
        with self.assertRaisesRegex(ValueError,'UNSCHEDULED'):
            c.begin((True,True),(False,)*7,(False,)*7,(False,)*7)

    def test_second_witness_cannot_be_inserted_without_disagreement(self):
        a,b=self.witnesses
        c=CausalTriangulator(_manifest('HONEST_SHARED_OUTPUT'),('device_A','device_B'),a,b)
        with self.assertRaisesRegex(ValueError,'NOT_REQUESTED'):
            c.resolve(PAIRS[0],(False,)*7)

    def test_bad_reading_type_fails_without_advancing(self):
        a,b=self.witnesses
        c=CausalTriangulator(_manifest('HONEST_SHARED_OUTPUT'),('device_A','device_B'),a,b)
        before=c.next_query()
        with self.assertRaises(ValueError):c.begin(PAIRS[0],[False]*7,(False,)*7,(False,)*7)
        self.assertEqual(c.next_query(),before)
        self.assertEqual(c.report()['physical_sensor_bits'],0)

    def test_predictions_abstain_before_independent_audit(self):
        a,b=self.witnesses
        c=CausalTriangulator(_manifest('HONEST_SHARED_OUTPUT'),('device_A','device_B'),a,b)
        pair=PAIRS[0]
        value=bool(pair[0]!=pair[1])
        self.assertTrue(c.begin(pair,(value,)*7,(value,)*7,
                                (a.expected(value,a.action),)*7))
        self.assertIsNone(c.predict(pair))

    def test_extra_root_is_not_authentication(self):
        a,b=self.witnesses
        c=CausalTriangulator(_manifest('HIDDEN_WITNESS_DEPENDENCY'),('device_A','device_B'),a,b)
        self.assertFalse(c.report()['root_independence_authenticated'])
        self.assertFalse(c.report()['coordinated_multi_root_compromise_excluded'])

    def test_older_concept_snapshots_immutable_after_attack(self):
        for case in ('CORRUPTED_SHARED_OUTPUT','BOTH_WITNESSES_COMPROMISED'):
            self.assertTrue(self.trial(case)['prior_unchanged'])


if __name__=='__main__':unittest.main()
