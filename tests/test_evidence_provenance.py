import unittest
from mentra.causal_evidence import MeasurementChannel, SourceClaim
from mentra.evidence_provenance import ProvenanceGraph, DependencyNode, RootAwareCausalRepair
from mentra.evidence_provenance_study import DEV_SEEDS,run_trial


class ProvenanceResearchTests(unittest.TestCase):
    def test_transitive_shared_root_detected_despite_different_sensor_names(self):
        graph=ProvenanceGraph((DependencyNode('common',()),
            DependencyNode('processor_A',('common',)),DependencyNode('processor_B',('common',)),
            DependencyNode('sensor_A',('processor_A',)),DependencyNode('sensor_B',('processor_B',))))
        r=RootAwareCausalRepair((MeasurementChannel('sensor_A','a'),MeasurementChannel('sensor_B','b')),
                                graph,())
        self.assertEqual(r.status,'UPSTREAM_PHYSICAL_DEPENDENCY_SHARED')
        self.assertIsNone(r.predict((False,True)))
        self.assertIn('common',r.report()['physical_upstream_overlap'])

    def test_duplicate_reporter_names_cannot_fake_two_sources(self):
        graph=ProvenanceGraph((DependencyNode('feed',()),DependencyNode('teacher_A',('feed',)),
                DependencyNode('teacher_B',('feed',)),DependencyNode('chip1',()),DependencyNode('chip2',()),
                DependencyNode('sensor_A',('chip1',)),DependencyNode('sensor_B',('chip2',))))
        r=RootAwareCausalRepair((MeasurementChannel('sensor_A','a'),MeasurementChannel('sensor_B','b')),
                                graph,('teacher_A','teacher_B'))
        self.assertTrue(r.calibrate({'sensor_A':((False,)*7,(True,)*7),
                                     'sensor_B':((False,)*7,(True,)*7)}))
        for src in ('teacher_A','teacher_B'):
            r.add_claim(SourceClaim(src,f'claimed_separate_{src}',(True,False,False,False)))
        self.assertEqual(r.report()['independent_claim_lineages'],1)
        self.assertEqual(len(set(r.report()['source_upstream_groups'].values())),1)

    def test_independent_ancestry_allows_probe(self):
        g=ProvenanceGraph((DependencyNode('root_A',()),DependencyNode('root_B',()),
            DependencyNode('sensor_A',('root_A',)),DependencyNode('sensor_B',('root_B',))))
        r=RootAwareCausalRepair((MeasurementChannel('sensor_A','a'),MeasurementChannel('sensor_B','b')),g,())
        self.assertEqual(r.status,'NEEDS_PHYSICAL_CALIBRATION')
        self.assertEqual(r.report()['physical_upstream_overlap'],[])

    def test_unknown_parent_rejected(self):
        with self.assertRaises(ValueError):ProvenanceGraph((DependencyNode('a',('missing',)),))

    def test_cycles_rejected(self):
        with self.assertRaises(ValueError):ProvenanceGraph((DependencyNode('a',('b',)),DependencyNode('b',('a',))))

    def test_missing_source_manifest_rejected(self):
        g=ProvenanceGraph((DependencyNode('sensor_A',()),DependencyNode('sensor_B',())))
        with self.assertRaises(ValueError):
            RootAwareCausalRepair((MeasurementChannel('sensor_A','a'),MeasurementChannel('sensor_B','b')),
                                  g,('unknown_teacher',))

    def test_missing_physical_manifest_rejected(self):
        g=ProvenanceGraph((DependencyNode('sensor_A',()),))
        with self.assertRaises(ValueError):
            RootAwareCausalRepair((MeasurementChannel('sensor_A','a'),MeasurementChannel('sensor_B','b')),g,())

    def test_unregistered_claim_fails_before_audit(self):
        g=ProvenanceGraph((DependencyNode('sensor_A',()),DependencyNode('sensor_B',())))
        r=RootAwareCausalRepair((MeasurementChannel('sensor_A','a'),MeasurementChannel('sensor_B','b')),g,())
        with self.assertRaises(ValueError):r.add_claim(SourceClaim('intruder','fake',(False,)*4))

    def test_development_truthful_independent_works(self):
        r=run_trial(DEV_SEEDS[0],'HONEST_INDEPENDENT')
        self.assertTrue(r['mastered']);self.assertEqual(r['correct'],104)

    def test_declared_common_mode_attack_refused(self):
        r=run_trial(DEV_SEEDS[0],'DECLARED_SHARED_UPSTREAM_ATTACK')
        self.assertEqual(r['status'],'UPSTREAM_PHYSICAL_DEPENDENCY_SHARED')
        self.assertEqual(r['covered'],0)

    def test_hidden_shared_dependency_still_beats_verifier(self):
        r=run_trial(DEV_SEEDS[1],'HIDDEN_SHARED_UPSTREAM_ATTACK')
        self.assertEqual(r['covered'],104)
        self.assertEqual(r['correct'],0)

    def test_honest_shared_dependency_conservatively_refused(self):
        r=run_trial(DEV_SEEDS[2],'HONEST_SHARED_UPSTREAM')
        self.assertEqual(r['covered'],0)

    def test_copied_false_newsfeed_deduplicated(self):
        r=run_trial(DEV_SEEDS[1],'COPIED_NEWSFEED_LIE')
        self.assertTrue(r['mastered'])
        self.assertEqual(r['source_lineages_distinct'],1)
        self.assertEqual(r['claim_verdicts']['teacher_A']['verdict'],'CONTRADICTED_BY_PHYSICAL_CHECKS')


if __name__=='__main__':unittest.main()
