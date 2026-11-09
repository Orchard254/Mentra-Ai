"""No-label temporal action alignment, fail-closed ambiguity and model state tests."""
import unittest
from copy import deepcopy

from mentra.intervention_drift import TemporalSignatures,SemanticDriftRepair
from mentra.intervention_drift_study import (
    TimedHiddenWorld,DEV_SEEDS,split,calibrate,learn_temporal_profile,run_seed,
)


class TemporalActionDriftTests(unittest.TestCase):
    def test_signed_serialization_and_replay_free_state(self):
        w=TimedHiddenWorld(DEV_SEEDS[0],'source')
        p=learn_temporal_profile(w,calibrate(w))
        restored=TemporalSignatures.from_snapshot(p.snapshot())
        self.assertEqual(restored.snapshot(),p.snapshot())
        self.assertTrue(restored._sealed)
        self.assertEqual(sum(restored.counts),96)
        self.assertEqual(len(restored.positive),8)
        self.assertEqual(len(restored.positive[0]),9)
        bad=deepcopy(p.snapshot())
        bad['positive'][0][0]+=1
        with self.assertRaisesRegex(ValueError,'TAMPERED_TEMPORAL_SNAPSHOT'):
            TemporalSignatures.from_snapshot(bad)
        with self.assertRaisesRegex(RuntimeError,'TEMPORAL_PROFILE_IS_FROZEN'):
            restored.observe(0,tuple(False for _ in range(9)))

    def test_refuse_incomplete_or_invalid_trial(self):
        p=TemporalSignatures()
        with self.assertRaisesRegex(ValueError,'INSUFFICIENT_TEMPORAL_EVIDENCE'):
            p.seal()
        with self.assertRaisesRegex(RuntimeError,'TEMPORAL_PROFILE_NOT_FROZEN'):
            p.signature(0)
        with self.assertRaises(ValueError):
            p.observe(0,(False,True))
        with self.assertRaises(ValueError):
            p.observe(8,tuple(False for _ in range(9)))
        with self.assertRaises(ValueError):
            p.observe(0,tuple(0 for _ in range(9)))

    def test_identifies_permuted_actions_and_second_semantic_drift(self):
        seed=DEV_SEEDS[0]
        source=TimedHiddenWorld(seed,'source')
        reference=learn_temporal_profile(source,calibrate(source))
        monitor=SemanticDriftRepair(reference)
        source_sha=monitor.reference_sha256
        self.assertIsNone(monitor.decode(tuple()))
        for shift in (2,7):
            room=TimedHiddenWorld(seed,'drifting_site',shift=shift)
            g=calibrate(room)
            result=monitor.repair(g,learn_temporal_profile(room,g))
            self.assertEqual(result.status,'SEMANTIC_DRIFT_DETECTED')
            self.assertEqual(result.observed_to_reference,room.observed_to_physical)
            for k in range(16):
                latent=tuple(bool(k>>(j%4)&1) for j in range(8))
                features=monitor.decode(room.measure(latent,('d',k)))
                self.assertEqual(features,latent)
        self.assertEqual(monitor.reference_sha256,source_sha)
        self.assertEqual(monitor.audit()['stored_raw_observation_rows'],0)

    def test_ambiguous_effects_revoke_previous_mapping(self):
        seed=DEV_SEEDS[0]
        source=TimedHiddenWorld(seed,'source')
        source_p=learn_temporal_profile(source,calibrate(source))
        monitor=SemanticDriftRepair(source_p)
        normal=TimedHiddenWorld(seed,'drifting_site',shift=3)
        g=calibrate(normal)
        self.assertTrue(monitor.repair(g,learn_temporal_profile(normal,g)).supported)
        uncertain=TimedHiddenWorld(seed,'drifting_site',shift=3,latency_mode='aliased')
        g2=calibrate(uncertain)
        result=monitor.repair(g2,learn_temporal_profile(uncertain,g2))
        self.assertEqual(result.status,'AMBIGUOUS')
        self.assertIsNone(monitor.decode(uncertain.measure(tuple(False for _ in range(8)),('probe',0))))
        self.assertIsNone(monitor.audit()['mapping'])

    def test_honest_unidentifiability_of_independent_timing_change(self):
        seed=DEV_SEEDS[0]
        old=TimedHiddenWorld(seed,'source')
        reference=learn_temporal_profile(old,calibrate(old))
        wrong=TimedHiddenWorld(seed,'drifting_site',shift=4,latency_mode='independent_shift')
        g=calibrate(wrong)
        result=SemanticDriftRepair(reference).inspect(learn_temporal_profile(wrong,g))
        # Distinct timing fingerprints can match confidently despite referring
        # to different physical factors; matching them is NOT proof of meaning.
        self.assertTrue(result.supported)
        self.assertNotEqual(result.observed_to_reference,wrong.observed_to_physical)

    def test_development_data_is_disjoint_and_all_three_seeds_report_controls(self):
        for seed in DEV_SEEDS:
            a,b,c=split(seed)
            self.assertEqual((len(a),len(b),len(c)),(80,64,112))
            self.assertEqual(len(set(a+b+c)),256)
            report=run_seed(seed)
            self.assertEqual(len(report['stages']),2)
            for stage in report['stages']:
                self.assertEqual(stage['target']['correct'],112)
                self.assertEqual(stage['source_retention']['correct'],112)
                self.assertTrue(stage['mapping_recovered'])
                self.assertFalse(stage['no_identity_repair']['mastered'])
            self.assertTrue(report['ambiguous_fingerprint']['abstained'])
            self.assertFalse(report['adversarial_physical_timing_changed']['transfer']['mastered'])
            self.assertEqual(report['real_label_cost']['drift_room_concept_labels'],0)
            self.assertEqual(report['intervention_cost']['temporal_rooms_observed'],5)

if __name__=='__main__':unittest.main()
