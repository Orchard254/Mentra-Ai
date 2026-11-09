"""Independent tests of autonomous instrument selection and abstention."""
from __future__ import annotations
import unittest
from mentra.causal_evidence import READS
from mentra.evidence_provenance import DependencyNode,ProvenanceGraph
from mentra.witness_discovery import CandidateInstrument,WitnessDiscoverer
from mentra.witness_discovery_study import _calibrate,_channel_specs,_manifest,_portfolio,run_trial


class WitnessDiscoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=17801
        cls.specs=_channel_specs(cls.seed)
        cls.portfolio=_portfolio(cls.seed)

    def new(self,case='HONEST'):
        return _calibrate(self.seed,case,self.specs,_manifest(self.specs,case))

    def test_discovers_the_two_distinct_instruments_without_names(self):
        student,chosen=self.new()
        self.assertEqual({next(t for n,t,_,_ in self.specs if n==w.name) for w in chosen},
                         {'goodA','goodB'})
        self.assertEqual(student.report()['status'],'SELECTED')
        self.assertEqual(student.report()['candidates'],12)

    def test_rejects_nuisance_correlations_and_noncausal_correlates(self):
        student,_=self.new()
        rejected=student.report()['rejected']
        typ={name:kind for name,kind,_,_ in self.specs}
        by_type={typ[name]:reason for name,reason in rejected.items()}
        self.assertEqual(by_type['spurious_context'],'NUISANCE_CONTEXT_DEPENDENCE')
        self.assertEqual(by_type['passive_correlate'],'PASSIVE_CORRELATION_NOT_INTERVENTIONAL')
        self.assertEqual(by_type['action_only'],'NO_OUTCOME_DISCRIMINATION')
        self.assertEqual(by_type['output_leak'],'DEPENDENT_ON_OUTCOME_DEVICE')
        self.assertEqual(by_type['ambiguous'],'AMBIGUOUS_CALIBRATION')

    def test_detects_disclosed_shared_upstream_root(self):
        student,chosen=self.new('DISCLOSED_SHARED_WITNESS_ROOT')
        self.assertIsNone(chosen)
        self.assertEqual(student.report()['status'],'NO_SUPPORTED_PAIR')
        self.assertIsNone(student.triangulator())

    def test_only_one_independent_valid_instrument_fails_closed(self):
        student,chosen=self.new('ONLY_ONE_VALID_WITNESS')
        self.assertIsNone(chosen)

    def test_missing_reference_cells_fails_closed(self):
        student,chosen=self.new('INCOMPLETE_REFERENCE_CALIBRATION')
        self.assertIsNone(chosen)
        self.assertIn('INCOMPLETE_CONTROLLED_INTERVENTIONS',student.report()['rejected'].values())

    def test_bad_argument_types(self):
        with self.assertRaisesRegex(ValueError,'INVALID_CANDIDATE_ID'):
            CandidateInstrument('not a name',1)
        with self.assertRaisesRegex(ValueError,'INVALID_CANDIDATE_ACTION_COST'):
            CandidateInstrument('good',True)
        with self.assertRaisesRegex(ValueError,'INVALID_CANDIDATE_PORTFOLIO'):
            WitnessDiscoverer(_manifest(self.specs,'HONEST'),('device_A','device_B'),())

    def test_outcome_sensors_must_have_shared_root(self):
        graph=ProvenanceGraph((DependencyNode('a',()),DependencyNode('b',()),
                               DependencyNode('p',()),DependencyNode('q',())))
        with self.assertRaisesRegex(ValueError,'OUTPUT_ROOT_GROUP_NOT_DECLARED'):
            WitnessDiscoverer(graph,('a','b'),(CandidateInstrument('p',1),CandidateInstrument('q',1)))

    def test_invalid_measurement_rejected_without_modifying_counters(self):
        graph=_manifest(self.specs,'HONEST')
        learner=WitnessDiscoverer(graph,('device_A','device_B'),
                tuple(CandidateInstrument(n,c) for n,_,c,_ in self.specs))
        with self.assertRaisesRegex(ValueError,'INVALID_SENSOR_BATCH'):
            learner.observe(self.specs[0][0],False,False,0,(False,True))
        self.assertEqual(learner.raw_bits_seen,0)
        with self.assertRaisesRegex(ValueError,'INVALID_CONTROLLED_INTERVENTION'):
            learner.observe(self.specs[0][0],False,False,2,(False,)*READS)
        self.assertEqual(learner.raw_bits_seen,0)

    def test_duplicate_calibration_rejected(self):
        graph=_manifest(self.specs,'HONEST')
        learner=WitnessDiscoverer(graph,('device_A','device_B'),
                tuple(CandidateInstrument(n,c) for n,_,c,_ in self.specs))
        learner.observe(self.specs[0][0],False,False,0,(False,)*READS)
        with self.assertRaisesRegex(ValueError,'DUPLICATE_CALIBRATION_CELL'):
            learner.observe(self.specs[0][0],False,False,0,(False,)*READS)
        self.assertEqual(learner.raw_bits_seen,READS)

    def test_cannot_append_after_selection(self):
        learner,_=self.new()
        with self.assertRaisesRegex(ValueError,'CALIBRATION_ALREADY_SEALED'):
            learner.observe(self.specs[0][0],False,False,0,(False,)*READS)
        with self.assertRaisesRegex(ValueError,'DISCOVERY_ALREADY_COMPLETED'):
            learner.select()

    def test_honest_heldout_and_retention(self):
        r=run_trial(self.seed,'HONEST',self.portfolio)
        self.assertEqual((r['covered'],r['correct'],r['source_retained_correct']),(104,104,104))
        self.assertTrue(r['source_snapshots_unchanged'])
        self.assertEqual(r['reference_clamp_trials'],96)
        self.assertEqual(r['calibration_sensor_bits'],96*READS)

    def test_corrupted_output_group_repaired(self):
        r=run_trial(self.seed,'CORRUPTED_OUTPUT_GROUP',self.portfolio)
        self.assertEqual(r['correct'],104)
        self.assertGreater(r['triangulation_actions'],8)

    def test_corrupted_primary_repaired(self):
        r=run_trial(self.seed,'CORRUPTED_PRIMARY_WITNESS',self.portfolio)
        self.assertEqual(r['correct'],104)

    def test_new_relation_learned_without_target_labels(self):
        r=run_trial(self.seed,'CHANGED_CONCEPT_OR',self.portfolio)
        self.assertEqual(r['correct'],104)
        self.assertEqual(r['new_target_labels'],0)

    def test_context_drift_never_certified(self):
        r=run_trial(self.seed,'CONTEXT_DRIFT_AUDIT',self.portfolio)
        self.assertEqual(r['covered'],0)
        self.assertIn('CONTEXT_DRIFT',r['status'])

    def test_hidden_common_root_makes_confident_error(self):
        r=run_trial(self.seed,'HIDDEN_SHARED_WITNESS_ROOT',self.portfolio)
        self.assertEqual((r['covered'],r['correct']),(104,0))

    def test_bad_reference_clamp_makes_confident_error(self):
        r=run_trial(self.seed,'REFERENCE_CLAMP_MISLABELED',self.portfolio)
        self.assertEqual((r['covered'],r['correct']),(104,0))

    def test_three_seed_developmental_reproduction(self):
        for seed in (17801,17802,17803):
            result=run_trial(seed,'HONEST')
            self.assertTrue(result['mastered'])


if __name__=='__main__':unittest.main()
