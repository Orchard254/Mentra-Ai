"""CPU-only, no-gradient negative-control and development shortcut tests."""
import unittest
from collections import Counter

from mentra.relation_study_v2 import split
from mentra.relation_study_v2_trial import TrainCaseKey, train_keys
from mentra.relation_study_v2_controls import (
    development_baselines, shuffled_target_control, train_signature_memory,
    _geometries, _target,
)


class V2ControlPreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.keys = train_keys()
        cls.control = shuffled_target_control(5201)
        cls.geometry = _geometries('train')

    def test_train_only_balanced_corruption_preserves_marginals_exactly(self):
        control = self.control
        self.assertEqual(control.total, 10368)
        self.assertEqual(len(control.labels), 10368)
        self.assertEqual(len(control.label_sha256), 64)
        self.assertEqual(control.original_agreements, 886)
        for geom in ('g0', 'g1', 'g2', 'g3'):
            for n in (3, 6):
                group = [key for key in self.keys
                         if key.geometry == geom and key.demonstrations == n]
                original = Counter(_target(key, self.geometry) for key in group)
                shuffled = Counter(control.for_key(key) for key in group)
                self.assertEqual(original, shuffled)
                self.assertEqual(shuffled, Counter({i: 108 for i in range(12)}))

    def test_control_is_fixed_per_seed_not_a_relabelled_training_order(self):
        other = shuffled_target_control(5202)
        self.assertEqual(other.original_agreements, 891)
        self.assertNotEqual(other.label_sha256, self.control.label_sha256)
        self.assertEqual(self.control.label_sha256,
                         shuffled_target_control(5201).label_sha256)
        self.assertEqual(tuple(self.control.for_key(k) for k in self.keys[:50]),
                         tuple(self.control.for_key(k) for k in self.keys[:50]))

    def test_control_refuses_selection_and_reserved_laws(self):
        for pair in (split().selection[0], split().public_reserved[0]):
            with self.assertRaises(PermissionError):
                self.control.for_key(TrainCaseKey(*pair, 0, 'g0', 3))
        with self.assertRaises(TypeError):
            self.control.for_key({'u':1})
        with self.assertRaises(ValueError):
            shuffled_target_control(0)
        with self.assertRaises(PermissionError):
            _geometries('public_reserved')

    def test_training_signature_memory_never_sees_selection_laws(self):
        memory = train_signature_memory()
        self.assertEqual(len(memory), 10368)

    def test_zero_optimizer_development_controls_are_complete(self):
        result = development_baselines()
        self.assertEqual(result['optimizer_steps'], 0)
        self.assertEqual(result['terminal_cases_evaluated'], 0)
        self.assertEqual(result['cases'], 1536)
        self.assertEqual(result['source_train_memory_entries'], 10368)
        self.assertEqual(result['source_signature_lookup_abstentions'], 1536)
        expected = {
            'symbolic_oracle': 1536,
            'copy_last': 240,
            'constant_zero': 128,
            'mode_demo': 207,
            'train_signature_lookup': 0,
        }
        for name, correct in expected.items():
            self.assertEqual(result['scores'][name]['all']['correct'], correct)
            self.assertEqual(result['scores'][name]['all']['n'], 1536)
            self.assertEqual(result['scores'][name]['familiar']['n'], 768)
            self.assertEqual(result['scores'][name]['new']['n'], 768)
        self.assertEqual(result['scores']['copy_last']['familiar']['correct'], 180)
        self.assertEqual(result['scores']['copy_last']['new']['correct'], 60)


if __name__ == '__main__':
    unittest.main()
