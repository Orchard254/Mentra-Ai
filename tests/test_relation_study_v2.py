"""Read-only V2 side-channel and phase isolation tests; no model training."""
import unittest
from itertools import product

from mentra.relation_study_v2 import (
    DEMONSTRATION_COUNTS, SELECTION_GEOMETRIES, TRAIN_GEOMETRIES,
    audit, make_case, require_training_authorization, split,
)


class RelationshipStudyV2Tests(unittest.TestCase):
    def test_fixed_coefficient_shape_holdout(self):
        x = split()
        self.assertEqual((len(x.train), len(x.selection), len(x.public_reserved)),
                         (108, 16, 20))
        self.assertFalse(set(x.train) & set(x.selection))
        self.assertFalse(set(x.train) & set(x.public_reserved))
        self.assertFalse(set(x.selection) & set(x.public_reserved))
        for pair in ((1, 1), (1, 11), (1, 2), (2, 1)):
            self.assertIn(pair, x.train)

    def test_geometry_is_independent_of_hidden_rule_and_constant(self):
        s = split()
        for phase, candidate_pairs, layouts in (
            ('train', (s.train[0], s.train[-1]), TRAIN_GEOMETRIES),
            ('selection', (s.selection[0], s.selection[-1]), SELECTION_GEOMETRIES),
        ):
            for layout, n in product(layouts, DEMONSTRATION_COUNTS):
                geometries = set()
                for u, v in candidate_pairs:
                    for c in (0, 5, 11):
                        sample = make_case(phase, (u, v, c), layout, n)
                        geometries.add((tuple((x.a, x.b) for x in sample.demonstrations),
                                        sample.query))
                self.assertEqual(len(geometries), 1)

    def test_learner_receives_no_law_or_phase_metadata(self):
        s = split()
        law = (*s.train[0], 3)
        case = make_case('train', law, 'g0', 3)
        payload = case.learner_payload()
        self.assertEqual(set(payload), {'demonstrations', 'query', 'target'})
        self.assertNotIn('coefficients', payload)
        self.assertNotIn('geometry_id', payload)
        self.assertNotIn('phase', payload)
        self.assertNotIn(payload['query'], tuple(x[:2] for x in payload['demonstrations']))

    def test_deny_reserved_phase_and_cross_phase_laws(self):
        s = split()
        with self.assertRaisesRegex(PermissionError, 'RESERVED_OR_UNREGISTERED'):
            make_case('public_reserved', (*s.public_reserved[0], 0), 'g0', 3)
        with self.assertRaisesRegex(PermissionError, 'RULE_PAIR_OUTSIDE_PHASE'):
            make_case('train', (*s.selection[0], 0), 'g0', 3)
        with self.assertRaisesRegex(PermissionError, 'RULE_PAIR_OUTSIDE_PHASE'):
            make_case('selection', (*s.train[0], 0), 'g0', 3)
        with self.assertRaisesRegex(ValueError, 'UNREGISTERED_GEOMETRY'):
            make_case('train', (*s.train[0], 0), 'h0', 3)
        with self.assertRaisesRegex(ValueError, 'UNREGISTERED_DEMONSTRATION_COUNT'):
            make_case('train', (*s.train[0], 0), 'g0', 2)

    def test_rejects_invalid_laws_and_does_not_normalize_bad_values(self):
        p = split().train[0]
        for law in (p, (p[0], p[1], -1), (True, p[1], 0), (12, p[1], 0)):
            with self.subTest(law=law):
                with self.assertRaises(ValueError):
                    make_case('train', law, 'g0', 3)

    def test_optimizer_authorization_is_explicitly_blocked(self):
        with self.assertRaisesRegex(PermissionError, 'TRAINING_NOT_AUTHORIZED'):
            require_training_authorization('OWNER_APPROVED_FOUNDATION_V1_BASELINE')

    def test_exhaustive_read_only_case_audit(self):
        r = audit()
        self.assertEqual(r['cases'], {'train': 10368, 'selection': 1536})
        self.assertEqual(r['geometries'], 12)
        self.assertEqual(r['candidate_rules'], 1728)
        self.assertTrue(r['source_law_independent_geometries'])
        self.assertFalse(r['reserved_terminal_is_secret'])
        self.assertFalse(r['training_authorized'])
        self.assertFalse(r['model_initialized'])
        self.assertEqual(r['optimizer_steps'], 0)


if __name__ == '__main__':
    unittest.main()
