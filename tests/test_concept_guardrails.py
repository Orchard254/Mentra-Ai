"""Tests for evidence-aware concept definitions, not a claim of semantics."""
from __future__ import annotations

from itertools import product
import json
import unittest

from mentra.concept_beliefs import ConceptBelief
from mentra.concept_guardrails import GuardedConceptBelief
from mentra.concept_guard_study import outclass_split, study
from mentra.concept_world import FEATURES, WORLDS, split_world


class FitGuardTests(unittest.TestCase):
    def test_in_class_worlds_keep_provisional_definitions_and_full_coverage(self):
        for world in WORLDS:
            with self.subTest(world=world.name):
                monitor = GuardedConceptBelief(world.name, FEATURES)
                train, test = split_world(world)
                for x in train:
                    monitor.observe(x, world.outcome(x))
                self.assertEqual(monitor.fit_status(), 'NO_MISMATCH_DETECTED_NOT_CERTIFIED')
                self.assertEqual(monitor.define().status, 'PROVISIONAL_DEFINITION')
                self.assertTrue(all(monitor.predict(x) == world.outcome(x) for x in test))
                self.assertEqual(monitor.next_action(), 'COLLECT_INFORMATIVE_OBSERVATION')

    def test_xor_and_or_reject_confident_wrong_hypothesis(self):
        train = outclass_split()[:40]
        test = outclass_split()[40:]
        for name, fn in (('xor', lambda x: x[0] != x[1]),
                         ('or', lambda x: x[0] or x[1])):
            with self.subTest(name=name):
                monitor = GuardedConceptBelief(name, FEATURES)
                base = ConceptBelief(name, FEATURES)
                for x in train:
                    monitor.observe(x, fn(x))
                    base.observe(x, fn(x))
                self.assertGreater(base.define().hypothesis_mass, .99)
                self.assertEqual(monitor.fit_status(), 'MODEL_FIT_MISMATCH_SUSPECTED')
                self.assertFalse(monitor.define().conditions)
                self.assertNotIn('My current hypothesis', monitor.define().in_words())
                self.assertTrue(all(monitor.predict(x) is None for x in test))
                self.assertIn('BROADER_MODEL', monitor.next_action())
                with self.assertRaisesRegex(RuntimeError, 'NOT_TRUSTWORTHY'):
                    monitor.ask_next((test[0], test[1]))

    def test_known_false_negative_is_not_reported_as_solved(self):
        train = outclass_split()[:40]
        monitor = GuardedConceptBelief('and_or_not_representable', FEATURES)
        for x in train:
            monitor.observe(x, (x[0] and x[1]) or x[2])
        # Important: broadening a model's hypothesis class still remains needed.
        self.assertEqual(monitor.fit_status(), 'NO_MISMATCH_DETECTED_NOT_CERTIFIED')
        self.assertEqual(monitor.define().status, 'PROVISIONAL_DEFINITION')

    def test_monitor_is_online_and_constant_size_no_raw_examples(self):
        monitor = GuardedConceptBelief('generic', FEATURES)
        before = monitor.state_summary()
        xs = list(product((False, True), repeat=6))
        for i in range(500):
            x = xs[i % len(xs)]
            monitor.observe(x, x[0])
        after = monitor.state_summary()
        self.assertEqual(after['observations'], 500)
        self.assertEqual(before['scalar_belief_slots'], after['scalar_belief_slots'])
        self.assertEqual(before['monitor_scalar_slots'], after['monitor_scalar_slots'])
        self.assertEqual(after['stored_raw_examples'], 0)
        state = monitor.export_belief()
        self.assertNotIn('examples', state)
        self.assertNotIn('history', state)
        self.assertFalse(any(key in state for key in ('features_seen', 'raw_labels', 'sample_ids')))
        self.assertEqual(len(json.dumps(state)) > 100, True)

    def test_explanations_distinguish_model_failure_from_low_confidence(self):
        early = GuardedConceptBelief('early', FEATURES)
        self.assertIn('more reliable observations', early.explain())
        xor = GuardedConceptBelief('xor', FEATURES)
        for x in outclass_split()[:40]:
            xor.observe(x, x[0] != x[1])
        self.assertIn('contradicted repeatedly', xor.explain())
        self.assertNotIn('My current hypothesis:', xor.explain())
        normal = GuardedConceptBelief(WORLDS[0].name, FEATURES)
        train, _ = split_world(WORLDS[0])
        for x in train:
            normal.observe(x, WORLDS[0].outcome(x))
        self.assertIn('My current hypothesis:', normal.explain())

    def test_no_definition_certified_with_fewer_than_twenty_observations(self):
        m = GuardedConceptBelief('early', FEATURES)
        for x in split_world(WORLDS[0])[0][:12]:
            m.observe(x, WORLDS[0].outcome(x))
        self.assertEqual(m.fit_status(), 'INSUFFICIENT_FIT_EVIDENCE')
        self.assertEqual(m.define().status, 'INSUFFICIENT_FIT_EVIDENCE')
        self.assertEqual(m.define().conditions, ())

    def test_wrong_assumed_feedback_noise_can_trigger_same_warning(self):
        w = WORLDS[0]
        train, _ = split_world(w)
        m = GuardedConceptBelief(w.name, FEATURES)
        flips = {2, 5, 10, 15, 20, 25, 30, 35}
        for i, x in enumerate(train):
            m.observe(x, not w.outcome(x) if i in flips else w.outcome(x))
        self.assertEqual(m.fit_status(), 'MODEL_FIT_MISMATCH_SUSPECTED')
        # This diagnostic alone cannot distinguish mislabeled observations
        # from a genuinely missing concept rule.

    def test_persisted_guard_includes_diagnostics_and_same_predictions(self):
        m = GuardedConceptBelief('xor', FEATURES)
        for x in outclass_split()[:40]:
            m.observe(x, x[0] != x[1])
        record = json.loads(json.dumps(m.export_belief()))
        rebuilt = GuardedConceptBelief.from_belief(record)
        self.assertEqual(rebuilt.state_summary(), m.state_summary())
        self.assertEqual(rebuilt.define(), m.define())
        for x in outclass_split()[40:]:
            self.assertEqual(rebuilt.predict(x), m.predict(x))

    def test_untrusted_snapshot_rejected(self):
        m = GuardedConceptBelief('x', FEATURES)
        m.observe((False,) * 6, False)
        state = m.export_belief()
        tests = [
            dict(state, format='WRONG'),
            dict(state, positive_observations=True),
            dict(state, positive_observations=2),
            dict(state, confident_contradictions=-1),
            dict(state, audit_valid='true'),
            dict(state, model_log_score=float('nan')),
            dict(state, reference_log_score=1.0),
            dict(state, nonexistent='injected'),
        ]
        for bad in tests:
            with self.subTest(case=bad.get("format"), fields=len(bad)):
                with self.assertRaises(ValueError):
                    GuardedConceptBelief.from_belief(bad)

    def test_corrected_label_invalidates_historical_prequential_evidence(self):
        w = WORLDS[0]
        train, _ = split_world(w)
        m = GuardedConceptBelief(w.name, FEATURES)
        first = train[0]
        m.observe(first, not w.outcome(first))
        for x in train[1:]:
            m.observe(x, w.outcome(x))
        m.correct(first, old_outcome=not w.outcome(first), new_outcome=w.outcome(first))
        self.assertEqual(m.fit_status(), 'EVIDENCE_REAUDIT_REQUIRED')
        self.assertEqual(m.define().status, 'EVIDENCE_REAUDIT_REQUIRED')
        self.assertIsNone(m.predict(train[-1]))
        self.assertEqual(GuardedConceptBelief.from_belief(m.export_belief()).fit_status(),
                         'EVIDENCE_REAUDIT_REQUIRED')
        self.assertIn('REBUILD', m.next_action())

    def test_invalid_observation_does_not_change_belief_or_score(self):
        m = GuardedConceptBelief('x', FEATURES)
        before = m.export_belief()
        with self.assertRaises(TypeError):
            m.observe((False,) * 5 + (1,), False)
        with self.assertRaises(TypeError):
            m.observe((False,) * 6, 1)
        with self.assertRaises(ValueError):
            m.observe((False,) * 5, True)
        self.assertEqual(before, m.export_belief())

    def test_monitor_asks_questions_before_mismatch_and_blocks_after(self):
        m = GuardedConceptBelief('x', FEATURES)
        x0, x1 = (False,) * 6, (True,) * 6
        self.assertIn(m.ask_next((x0, x1)), (x0, x1))
        self.assertEqual(m.fit_status(), 'INSUFFICIENT_FIT_EVIDENCE')
        for x in outclass_split()[:40]:
            m.observe(x, x[0] != x[1])
        with self.assertRaises(RuntimeError):
            m.ask_next((x0, x1))

    def test_noisy_teacher_does_not_automatically_equal_misspecification(self):
        w = WORLDS[0]
        train, _ = split_world(w)
        m = GuardedConceptBelief(w.name, FEATURES)
        flips = {2, 10}
        for i, x in enumerate(train):
            m.observe(x, not w.outcome(x) if i in flips else w.outcome(x))
        self.assertNotEqual(m.fit_status(), 'MODEL_FIT_MISMATCH_SUSPECTED')

    def test_study_preserves_original_failures_and_separate_coverage(self):
        data = study()
        rows = {r['concept']:r for r in data['public_test_conditions']}
        self.assertEqual(len(rows), 7)
        for name in [w.name for w in WORLDS]:
            self.assertEqual(rows[name]['guard_covered'], 24)
            self.assertEqual(rows[name]['guard_selective_accuracy'], 1.)
        for name in ('xor_01', 'or_01'):
            self.assertEqual(rows[name]['guard_covered'], 0)
            self.assertIsNone(rows[name]['guard_selective_accuracy'])
            self.assertEqual(rows[name]['original_unguarded_accuracy'], 17/24)
        self.assertEqual(rows['and_or_01_2']['guard_covered'], 24)
        self.assertEqual(rows['and_or_01_2']['original_unguarded_accuracy'], .75)
        self.assertTrue(data['heuristic_thresholds_inspected_against_these_same_cases'])


if __name__ == '__main__':
    unittest.main()
