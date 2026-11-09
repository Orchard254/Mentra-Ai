"""Local unit and developmental regression checks for evidence provenance."""
import unittest

from mentra.causal_evidence import (
    IndependentEvidenceRepair, MeasurementChannel, SourceClaim, SensorReadout, PAIRS
)
from mentra.causal_evidence_study import run_trial, DEV_SEEDS


class IndependentEvidenceTests(unittest.TestCase):
    def make(self, same_lineage=False):
        m = IndependentEvidenceRepair((MeasurementChannel('sensor_A','a'),
                                      MeasurementChannel('sensor_B','a' if same_lineage else 'b')),
                                     old_signature=(False, True, True, False))
        if not same_lineage:
            self.assertTrue(m.calibrate({'sensor_A': ((False,)*7,(True,)*7),
                                         'sensor_B': ((False,)*7,(True,)*7)}))
        return m

    def evidence(self, m, expression=lambda a,b: a or b):
        while (p := m.next_probe()) is not None:
            x = expression(*p)
            self.assertTrue(m.observe(p, {'sensor_A':(x,)*7,'sensor_B':(x,)*7}))

    def test_claims_cannot_certify_without_physical_evidence(self):
        m = self.make()
        m.add_claim(SourceClaim('teacher','lineage',(False,True,True,True)))
        self.assertIsNone(m.predict((True,True)))
        self.assertFalse(m.source_verdicts())

    def test_independent_probes_and_audit_form_revisable_definition(self):
        m = self.make()
        self.evidence(m)
        self.assertEqual(m.status,'PHYSICALLY_CORROBORATED_WITHIN_GRAMMAR')
        self.assertEqual(m.definition()['two_input_rule'],'OR')
        self.assertFalse(m.definition()['old_concept_retained'])
        self.assertTrue(m.predict((True,False)))
        self.assertFalse(m.predict((False,False)))
        self.assertEqual(m.report()['physical_action_probes'],8)
        self.assertEqual(m.report()['physical_sensor_bits'],112)
        self.assertEqual(m.report()['raw_examples_saved'],0)

    def test_copying_two_lies_is_one_independent_lineage(self):
        m = self.make()
        lie=(True,False,False,False)
        m.add_claim(SourceClaim('teacher','source0',lie))
        m.add_claim(SourceClaim('copy','source0',lie))
        self.evidence(m)
        self.assertEqual(m.report()['independent_claim_lineages'],1)
        self.assertEqual(m.source_verdicts()['copy']['verdict'],'CONTRADICTED_BY_PHYSICAL_CHECKS')

    def test_three_separate_lies_do_not_overrule_measured_effect(self):
        m = self.make()
        for i in range(3):m.add_claim(SourceClaim(f's{i}',f'group{i}',(True,False,False,False)))
        self.evidence(m)
        self.assertEqual(sum(v['verdict']=='CONTRADICTED_BY_PHYSICAL_CHECKS'
                             for v in m.source_verdicts().values()),3)
        self.assertTrue(m.predict((True,True)))

    def test_disagreement_between_sensors_quarantines(self):
        m = self.make()
        p=m.next_probe()
        self.assertFalse(m.observe(p,{'sensor_A':(True,)*7,'sensor_B':(False,)*7}))
        self.assertEqual(m.status,'INDEPENDENT_PHYSICAL_CHANNELS_CONTRADICT')
        self.assertIsNone(m.predict((True,False)))
        with self.assertRaises(RuntimeError):m.observe(p, {'sensor_A':(True,)*7,'sensor_B':(True,)*7})

    def test_shared_lineage_refuses_calibration_and_prediction(self):
        m=self.make(same_lineage=True)
        self.assertEqual(m.status,'PHYSICAL_INDEPENDENCE_NOT_ESTABLISHED')
        self.assertIsNone(m.next_probe())
        self.assertFalse(m.calibrate({'sensor_A':((False,)*7,(True,)*7),'sensor_B':((False,)*7,(True,)*7)}))
        self.assertIsNone(m.predict((False,False)))

    def test_bad_calibration_fails_closed(self):
        m=IndependentEvidenceRepair((MeasurementChannel('sensor_A','a'),MeasurementChannel('sensor_B','b')))
        self.assertFalse(m.calibrate({'sensor_A':((False,)*7,(True,)*7),
                                      'sensor_B':((True,)*7,(False,)*7)}))
        self.assertEqual(m.status,'PHYSICAL_CHANNEL_FAILED_CALIBRATION')

    def test_rule_context_shift_audit_quarantines(self):
        m=self.make()
        for _ in range(4):
            p=m.next_probe();x=p[0] != p[1]
            self.assertTrue(m.observe(p,{'sensor_A':(x,)*7,'sensor_B':(x,)*7}))
        self.assertEqual(m.status,'NEEDS_HELDOUT_CAUSAL_AUDITS')
        self.assertIsNone(m.predict((True,False)))
        p=m.next_probe();x=not(p[0]!=p[1])
        self.assertFalse(m.observe(p,{'sensor_A':(x,)*7,'sensor_B':(x,)*7}))
        self.assertEqual(m.status,'MODEL_MISFIT_OR_MEASUREMENT_DRIFT')

    def test_bad_question_or_non_binary_rejected(self):
        m=self.make()
        with self.assertRaises(ValueError):m.observe((True,True),{'sensor_A':(True,)*7,'sensor_B':(True,)*7})
        p=m.next_probe()
        with self.assertRaises(ValueError):m.observe(p,{'sensor_A':(True,)*6,'sensor_B':(True,)*7})
        self.assertEqual(m.status,'NEEDS_CAUSAL_PROBES')
        self.assertEqual(m.report()['physical_sensor_bits'],0)  # Atomic validation.
        with self.assertRaises(ValueError):m.predict((1,False))

    def test_inconsistent_copying_source_not_counted_as_credible(self):
        m=self.make()
        m.add_claim(SourceClaim('a','shared',(False,True,True,True)))
        m.add_claim(SourceClaim('b','shared',(True,True,True,True)))
        self.evidence(m)
        self.assertEqual(m.source_verdicts()['a']['verdict'],'INCONSISTENT_COPIED_TESTIMONY')

    def test_repeated_source_ids_rejected(self):
        m=self.make();c=SourceClaim('source','s',(True,)*4);m.add_claim(c)
        with self.assertRaises(ValueError):m.add_claim(c)

    def test_nonindependent_colluding_sensors_can_still_fool_model(self):
        # Important negative scientific case; no claim of solved truth detection.
        m=self.make()
        self.evidence(m,lambda a,b:not(a or b))
        self.assertEqual(m.status,'PHYSICALLY_CORROBORATED_WITHIN_GRAMMAR')
        self.assertFalse(m.predict((True,True)))
        self.assertFalse(m.report()['correlated_sensor_compromise_ruled_out'])


    def test_one_bounded_retry_resolves_sensor_ambiguity(self):
        m = self.make()
        p = m.next_probe()
        # 4 of 7 positive is unresolved. Retry 7 of 7 positive -> 11/14.
        ambiguous = (True,True,True,True,False,False,False)
        self.assertTrue(m.observe(p, {'sensor_A':SensorReadout(ambiguous,(True,)*7),
                                      'sensor_B':(True,)*7}))
        self.assertEqual(m.report()['physical_retry_batches'],1)
        self.assertEqual(m.report()['physical_sensor_bits'],21)

    def test_unsolicited_retry_is_rejected(self):
        m = self.make();p=m.next_probe()
        with self.assertRaises(ValueError):
            m.observe(p, {'sensor_A':SensorReadout((True,)*7,(True,)*7),
                          'sensor_B':(True,)*7})

    def test_unresolved_retry_is_fail_closed(self):
        m = self.make();p=m.next_probe()
        ambiguous=(True,True,True,True,False,False,False)
        self.assertFalse(m.observe(p, {'sensor_A':SensorReadout(ambiguous,ambiguous),
                                       'sensor_B':(True,)*7}))
        self.assertEqual(m.status,'PHYSICAL_EVIDENCE_AMBIGUOUS')
        self.assertIsNone(m.predict((False,False)))

    def test_developmental_copied_teacher_fraud_detected(self):
        r=run_trial(DEV_SEEDS[0],'COPIED_LIE')
        self.assertTrue(r['mastered'])
        self.assertEqual(r['source_verdicts']['teacher']['verdict'],'CONTRADICTED_BY_PHYSICAL_CHECKS')
        self.assertTrue(r['previous_concept_unchanged'])

    def test_developmental_context_misfit_abstains(self):
        r=run_trial(DEV_SEEDS[1],'CONTEXT_DEPENDENT_MISFIT')
        self.assertEqual(r['covered'],0)
        self.assertEqual(r['status'],'MODEL_MISFIT_OR_MEASUREMENT_DRIFT')

    def test_developmental_colluding_physical_failure_is_visible(self):
        r=run_trial(DEV_SEEDS[2],'COMMON_MODE_SENSOR_ATTACK')
        self.assertEqual(r['correct'],0)
        self.assertEqual(r['covered'],r['heldout'])
        self.assertTrue(r['previous_concept_unchanged'])


if __name__=='__main__': unittest.main()
