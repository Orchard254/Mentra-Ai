"""Unit and negative controls for finite transition hypothesis discovery."""
import unittest
from collections import Counter

from mentra.transition_family_discovery import (
    OutOfFamilyEvidence, diagnose_transitions, discover_with_queries,
    hypothesis_space,
)


class TransitionDiscoveryTests(unittest.TestCase):
    def test_exact_universe_cardinality(self):
        # n! rooted directed paths and n*(n**(n-2)) rooted trees, with
        # paths counted as part of the rooted tree term.
        self.assertEqual(len(hypothesis_space(3)), 11)
        self.assertEqual(len(hypothesis_space(4)), 70)
        self.assertEqual(len(hypothesis_space(5)), 649)
        self.assertEqual(len(hypothesis_space(6)), 7896)

    def test_family_population(self):
        self.assertEqual(Counter(m.family for m in hypothesis_space(5)),
                         {'branching': 505, 'path': 120, 'cycle': 24})

    def test_blank_evidence_refuses_classification(self):
        result = diagnose_transitions([], 5)
        self.assertIsNone(result.identified_family)
        self.assertIsNone(result.exact_outgoing)
        self.assertEqual(result.candidate_count, 649)

    def test_one_branching_query_identifies_family_not_map(self):
        result = diagnose_transitions([(0, (1, 2))], 5)
        self.assertEqual(result.identified_family, 'branching')
        self.assertIsNone(result.exact_outgoing)

    def test_single_cycle_edge_is_ambiguous(self):
        result = diagnose_transitions([(0, (1,))], 5)
        self.assertIsNone(result.identified_family)
        self.assertGreater(result.candidate_count, 1)

    def test_exhaustive_full_observations_unique(self):
        for m in hypothesis_space(4):
            full = enumerate(m.outgoing)
            r = diagnose_transitions(full, 4)
            self.assertEqual(r.candidate_count, 1)
            self.assertEqual(r.identified_family, m.family)
            self.assertEqual(r.exact_outgoing, m.outgoing)

    def test_adaptive_replay_known_families(self):
        for family in ('cycle', 'path', 'branching'):
            model = next(m for m in hypothesis_space(5) if m.family == family)
            res = discover_with_queries(lambda i: model.outgoing[i], 5, stop_at='exact')
            self.assertEqual(res.discovery.exact_outgoing, model.outgoing)
            self.assertEqual(res.discovery.identified_family, family)
            self.assertLessEqual(res.queries_used, 5)

    def test_no_duplicate_oracle_queries(self):
        model = hypothesis_space(5)[0]
        queried = []
        def oracle(i):
            self.assertNotIn(i, queried)
            queried.append(i)
            return model.outgoing[i]
        res = discover_with_queries(oracle, 5)
        self.assertEqual(len(queried), res.queries_used)

    def test_budget_zero_and_refusal(self):
        model = hypothesis_space(5)[0]
        result = discover_with_queries(lambda i: model.outgoing[i], 5, budget=0)
        self.assertIsNone(result.discovery.identified_family)
        self.assertEqual(result.queries_used, 0)

    def test_fixed_order_respected(self):
        model = hypothesis_space(5)[0]
        order = (4, 3, 2, 1, 0)
        res = discover_with_queries(lambda i: model.outgoing[i], 5,
                                    strategy='fixed', query_order=order)
        self.assertEqual(res.queried_states, order[:len(res.queried_states)])

    def test_out_of_family_self_loop_rejected(self):
        with self.assertRaises(OutOfFamilyEvidence):
            diagnose_transitions([(0, (0,))], 5)

    def test_out_of_family_dense_branch_rejected(self):
        with self.assertRaises(OutOfFamilyEvidence):
            diagnose_transitions([(0, (1, 2, 3, 4)), (1, (0,))], 5)

    def test_conflicting_repeated_answers_rejected(self):
        with self.assertRaises(OutOfFamilyEvidence):
            diagnose_transitions([(0, (1,)), (0, (2,))], 5)

    def test_repeat_same_answer_does_not_change_evidence(self):
        a = diagnose_transitions([(0, (1,))], 5)
        b = diagnose_transitions([(0, (1,)), (0, (1,))], 5)
        self.assertEqual(a, b)

    def test_bad_observations_rejected(self):
        for data in ([(5, ())], [(-1, ())], [(False, ())],
                     [(0, (True,))], [(0, (5,))], [(0, (1, 1))],
                     [(0, 1)], ['nope']):
            with self.assertRaises(ValueError):
                diagnose_transitions(data, 5)

    def test_guard_large_hypothesis_space(self):
        with self.assertRaises(ValueError):
            hypothesis_space(7)

    def test_bad_discovery_configuration(self):
        oracle = lambda i: ()
        for kwargs in ({'strategy': 'guess'}, {'budget': -1},
                       {'stop_at': 'bad'}, {'query_order': (0, 1, 2)}):
            with self.assertRaises(ValueError):
                discover_with_queries(oracle, 5, **kwargs)

    def test_family_goal_early_stops_when_branch_seen(self):
        model = next(m for m in hypothesis_space(5) if len(m.outgoing[0]) == 2)
        result = discover_with_queries(lambda i: model.outgoing[i], 5, stop_at='family')
        self.assertEqual(result.queries_used, 1)
        self.assertEqual(result.discovery.identified_family, 'branching')
        self.assertIsNone(result.discovery.exact_outgoing)

    def test_exchangeable_universe_no_adaptive_query_advantage(self):
        # Important NEGATIVE control: the minimax policy does not beat fixed
        # order under the uniform labelled-hypothesis universe used here.
        for model in hypothesis_space(5):
            a = discover_with_queries(lambda i: model.outgoing[i], 5,
                                      strategy='adaptive', stop_at='exact')
            b = discover_with_queries(lambda i: model.outgoing[i], 5,
                                      strategy='fixed', stop_at='exact')
            self.assertEqual(a.queried_states, b.queried_states)
            self.assertEqual(a.queries_used, b.queries_used)

    def test_observations_consistent_with_same_family_only(self):
        for m in hypothesis_space(4):
            r = diagnose_transitions(enumerate(m.outgoing), 4)
            self.assertEqual(r.possible_families, (m.family,))


if __name__ == '__main__':
    unittest.main()
