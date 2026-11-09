"""Read-only development-report fixtures, not neural model experiments."""
from dataclasses import replace
import unittest

from mentra.relation_study_v2 import SELECTION_GEOMETRIES, make_case, split
from mentra.relation_study_v2_trial import (
    DevelopmentPrediction, score_development_predictions,
)


def rows_for_rule_oracle():
    return tuple(
        DevelopmentPrediction(u, v, c, geometry, demo_count,
                              make_case('selection', (u,v,c), geometry, demo_count).answer)
        for u, v in split().selection
        for c in range(12)
        for geometry in SELECTION_GEOMETRIES
        for demo_count in (3, 6)
    )


class DevelopmentScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle_fixture = rows_for_rule_oracle()

    def test_exact_grid_and_layout_strata_report_separately(self):
        report = score_development_predictions(self.oracle_fixture)
        self.assertEqual(report['total'], {'correct':1536, 'n':1536, 'accuracy':1.0})
        self.assertEqual(report['by_stratum']['known_layout']['n'], 768)
        self.assertEqual(report['by_stratum']['new_layout']['n'], 768)
        self.assertEqual(report['by_stratum']['three_demos']['n'], 768)
        self.assertEqual(report['by_stratum']['six_demos']['n'], 768)
        self.assertTrue(all(v['n']==384 for v in report['by_geometry'].values()))
        self.assertFalse(report['global_mastery_certified'])
        self.assertEqual(report['optimizer_steps_executed_by_this_function'], 0)

    def test_partial_or_duplicate_scores_fail_closed(self):
        with self.assertRaisesRegex(AssertionError, 'INCOMPLETE_OR_EXCESS'):
            score_development_predictions(self.oracle_fixture[:-1])
        with self.assertRaisesRegex(AssertionError, 'DUPLICATED_DEV_CASE'):
            score_development_predictions(self.oracle_fixture[:-1] +
                                          (self.oracle_fixture[0],))

    def test_forbid_train_or_reserved_law_in_scoring(self):
        train = split().train[0]
        reserved = split().public_reserved[0]
        for pair in (train, reserved):
            with self.subTest(pair=pair):
                bad = replace(self.oracle_fixture[0], u=pair[0], v=pair[1])
                with self.assertRaises(PermissionError):
                    score_development_predictions((bad,) + self.oracle_fixture[1:])

    def test_invalid_prediction_type_and_value_fail_closed(self):
        for bad in (-1, 12, True, 'a'):
            with self.subTest(value=bad):
                rows = (replace(self.oracle_fixture[0], predicted_symbol=bad),) + self.oracle_fixture[1:]
                with self.assertRaises(ValueError):
                    score_development_predictions(rows)
        with self.assertRaises(TypeError):
            score_development_predictions(list(self.oracle_fixture))

    def test_wrong_answers_count_but_do_not_raise(self):
        changed = tuple(replace(r, predicted_symbol=(r.predicted_symbol+1)%12)
                        for r in self.oracle_fixture)
        report = score_development_predictions(changed)
        self.assertEqual(report['total']['accuracy'], 0.0)
        self.assertEqual(report['by_stratum']['new_layout']['accuracy'], 0.0)


if __name__ == '__main__':
    unittest.main()
