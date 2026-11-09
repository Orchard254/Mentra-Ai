"""Actual pure-stdlib tests of a symbolic oracle; no neural training."""
import unittest
from dataclasses import FrozenInstanceError
from itertools import product

from mentra.shared_relation_inducer import (
    AmbiguousRelationError, Example, InconsistentRelationError, Relation,
    deterministic_episode, encode_episode, infer_relation, invertible_triple,
)


class SharedRelationInducerTests(unittest.TestCase):
    def test_exhaustive_mod12_laws_generalize_from_variable_demonstrations(self):
        # Strong structural check: all 1728 laws, two deterministic contexts,
        # and an unseen query per context (no stored task IDs).
        for u, v, c in product(range(12), repeat=3):
            law = Relation(u, v, c)
            demos1, query1, answer1 = deterministic_episode(law, 'first', demonstration_count=3)
            demos2, query2, answer2 = deterministic_episode(law, 'second', demonstration_count=6)
            self.assertEqual(infer_relation(demos1), law)
            self.assertEqual(infer_relation(demos2), law)
            self.assertEqual(infer_relation(demos1).predict(*query1), answer1)
            self.assertEqual(infer_relation(demos2).predict(*query2), answer2)
            self.assertNotIn(query1, [(row.a, row.b) for row in demos1])
            self.assertNotIn(query2, [(row.a, row.b) for row in demos2])

    def test_demo_locations_do_not_encode_hidden_law(self):
        laws = (Relation(1, 1, 0), Relation(7, 9, 4), Relation(11, 0, 10))
        episodes = [deterministic_episode(law, 'shared-case', demonstration_count=6)
                    for law in laws]
        pairs = [tuple((row.a, row.b) for row in ep[0]) for ep in episodes]
        queries = [ep[1] for ep in episodes]
        self.assertTrue(all(x == pairs[0] for x in pairs))
        self.assertTrue(all(x == queries[0] for x in queries))
        self.assertNotEqual(tuple(row.answer for row in episodes[0][0]),
                            tuple(row.answer for row in episodes[1][0]))

    def test_reserved_pairs_never_appear_in_demonstrations_or_queries(self):
        law = Relation(2, 5, 9)
        baseline_demos, baseline_query, _ = deterministic_episode(law, 'reserve-me')
        withheld = (baseline_query, (baseline_demos[0].a, baseline_demos[0].b))
        demos, query, target = deterministic_episode(
            law, 'reserve-me', demonstration_count=6, reserved_queries=withheld)
        self.assertNotIn(query, withheld)
        self.assertTrue(all((row.a, row.b) not in withheld for row in demos))
        self.assertEqual(target, law.predict(*query))
        with self.assertRaisesRegex(ValueError, 'INSUFFICIENT_NONRESERVED'):
            deterministic_episode(law, 'reserve-me', reserved_queries=tuple(
                (a, b) for a in range(12) for b in range(12) if (a, b) != (0, 0)))

    def test_ambiguous_demonstrations_fail_closed(self):
        rows = (Example(0, 0, 1), Example(0, 1, 2), Example(0, 2, 3))
        self.assertFalse(invertible_triple(rows))
        with self.assertRaisesRegex(AmbiguousRelationError, 'NO_INVERTIBLE'):
            infer_relation(rows)
        with self.assertRaisesRegex(AmbiguousRelationError, 'TOO_FEW'):
            infer_relation(rows[:2])

    def test_inconsistent_extra_example_is_rejected(self):
        law = Relation(3, 2, 7)
        demos, _, _ = deterministic_episode(law, 'noise', demonstration_count=6)
        corrupt = (*demos[:5], Example(demos[5].a, demos[5].b, (demos[5].answer+1) % 12))
        with self.assertRaisesRegex(InconsistentRelationError, 'CONTRADICTORY'):
            infer_relation(corrupt)

    def test_order_independence_of_inference(self):
        law = Relation(3, 5, 7)
        demos, query, target = deterministic_episode(law, 'permute', demonstration_count=6)
        self.assertEqual(infer_relation(tuple(reversed(demos))).predict(*query), target)
        self.assertEqual(infer_relation(demos[1:] + demos[:1]), law)

    def test_stateless_old_episode_stability(self):
        first = Relation(1, 1, 0)
        second = Relation(7, 9, 4)
        first_demos, query, expected = deterministic_episode(first, 'old')
        before = infer_relation(first_demos).predict(*query)
        _ = infer_relation(deterministic_episode(second, 'new')[0])
        after = infer_relation(first_demos).predict(*query)
        self.assertEqual((before, after), (expected, expected))
        self.assertFalse(hasattr(infer_relation, 'optimizer'))
        with self.assertRaises(FrozenInstanceError):
            first.u = 2

    def test_prompt_is_neutral_and_fits_original_context(self):
        law = Relation(2, 3, 1)
        for count, expected_len in ((3, 21), (6, 36)):
            demos, query, _ = deterministic_episode(law, 'context', demonstration_count=count)
            prompt = encode_episode(demos, query)
            self.assertEqual(len(prompt), expected_len)
            self.assertTrue(prompt.startswith('~?|'))
            self.assertTrue(prompt.endswith('>'))
            self.assertFalse('~1|' in prompt)

    def test_prompt_does_not_allow_query_or_demonstration_leakage(self):
        law = Relation(2, 3, 1)
        demos, query, _ = deterministic_episode(law, 'encoded-leakage')
        with self.assertRaisesRegex(ValueError, 'QUERY_ALREADY_DEMONSTRATED'):
            encode_episode(demos, (demos[0].a, demos[0].b))
        with self.assertRaisesRegex(ValueError, 'DUPLICATED_DEMONSTRATION'):
            encode_episode((demos[0], demos[0], demos[1]), query)
        with self.assertRaisesRegex(ValueError, 'INVALID_DEMONSTRATION_COUNT'):
            encode_episode(demos[:2], query)

    def test_invalid_input_values_not_silently_reduced(self):
        with self.assertRaises(ValueError):
            Relation(1, 1, 1).predict(-1, 1)
        with self.assertRaises(ValueError):
            infer_relation((Example(True, 0, 0),) * 3)
        with self.assertRaises(ValueError):
            deterministic_episode(Relation(1, 1, 1), 'x', demonstration_count=7)
        with self.assertRaises(ValueError):
            encode_episode((Example(0, 0, 0),) * 3, (0, 1), modulus=7)

    def test_no_task_identifier_or_mutable_training_state(self):
        r = infer_relation((Example(0, 0, 0), Example(1, 0, 2), Example(0, 1, 3)))
        self.assertEqual((r.u, r.v, r.c), (2, 3, 0))
        self.assertEqual(set(vars(r)), {'u', 'v', 'c', 'modulus'})


if __name__ == '__main__':
    unittest.main()
