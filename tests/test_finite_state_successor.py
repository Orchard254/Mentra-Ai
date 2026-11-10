"""Regression tests for bounded finite-state successor inference."""
import unittest

from mentra.finite_state_successor import (
    InsufficientTransitionEvidence,
    InconsistentTransitionEvidence,
    infer_unique_successor,
    learn_successor_from_queries,
)


class SuccessorInferenceTests(unittest.TestCase):
    def setUp(self):
        self.cycle = tuple((i + 1) % 8 for i in range(8))

    def test_six_labels_infer_unique_cycle(self):
        for missing in ((0, 1), (0, 5), (6, 7)):
            edges = [(i, self.cycle[i]) for i in range(8) if i not in missing]
            self.assertEqual(infer_unique_successor(edges), self.cycle)

    def test_five_labels_refuse_ambiguity(self):
        with self.assertRaises(InsufficientTransitionEvidence):
            infer_unique_successor([(i, self.cycle[i]) for i in range(5)])

    def test_seven_and_eight_labels(self):
        for count in (7, 8):
            self.assertEqual(infer_unique_successor([(i, self.cycle[i]) for i in range(count)]), self.cycle)

    def test_repeated_identical_observation_allowed(self):
        edges = [(i, self.cycle[i]) for i in range(6)] + [(1, self.cycle[1])]
        self.assertEqual(infer_unique_successor(edges), self.cycle)

    def test_contradictory_source_rejected(self):
        with self.assertRaises(InconsistentTransitionEvidence):
            infer_unique_successor([(0, 1), (0, 2)])

    def test_duplicate_destination_rejected(self):
        with self.assertRaises(InconsistentTransitionEvidence):
            infer_unique_successor([(0, 1), (2, 1)])

    def test_invalid_partial_cycle_rejected(self):
        with self.assertRaises(InconsistentTransitionEvidence):
            infer_unique_successor([(0, 1), (1, 0)] + [(i, i + 1) for i in range(2, 7)])

    def test_invalid_state_and_transition_rejected(self):
        for observations in ([(-1, 0)], [(8, 0)], [(0, True)], [(False, 1)], [(0,)], ["bad"]):
            with self.assertRaises(ValueError):
                infer_unique_successor(observations)
        with self.assertRaises(ValueError):
            infer_unique_successor([], n_states=2)

    def test_valid_but_different_cycle(self):
        other = (2, 3, 4, 5, 6, 7, 1, 0)
        self.assertEqual(infer_unique_successor([(i, other[i]) for i in range(8)]), other)

    def test_adaptive_queries_stop_at_six(self):
        calls = []
        def oracle(x):
            calls.append(x)
            return self.cycle[x]
        result, observations = learn_successor_from_queries(oracle, [7, 4, 2, 1, 0, 3, 6, 5])
        self.assertEqual(result, self.cycle)
        self.assertEqual(len(observations), 6)
        self.assertEqual(len(calls), 6)

    def test_low_budget_refuses_without_guessing(self):
        calls = []
        def oracle(x):
            calls.append(x)
            return self.cycle[x]
        with self.assertRaises(InsufficientTransitionEvidence):
            learn_successor_from_queries(oracle, list(range(8)), budget=5)
        self.assertEqual(len(calls), 5)

    def test_bad_query_configuration(self):
        for order in ([0] * 8, list(range(7))):
            with self.assertRaises(ValueError):
                learn_successor_from_queries(lambda x: self.cycle[x], order)
        with self.assertRaises(ValueError):
            learn_successor_from_queries(lambda x: self.cycle[x], list(range(8)), budget=-1)


if __name__ == "__main__":
    unittest.main()
