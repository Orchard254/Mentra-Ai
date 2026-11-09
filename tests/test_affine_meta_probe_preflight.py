"""Pure-standard-library tests for withheld affine *rule* generalization.

No model loads, no optimizer, no use of Foundation sealed tests.
"""
import unittest

from mentra.affine_meta_probe_preflight import (
    ANCHORS, REPLICAS, audit, coefficient_split, infer_coefficients, make_case,
    mod_value, query_pair,
)


class AffineMetaProbePreflightTests(unittest.TestCase):
    def test_rule_pair_holdout_excludes_all_offsets(self):
        sp = coefficient_split()
        self.assertEqual((len(sp.train), len(sp.selection),
                          len(sp.public_reserved)), (108, 16, 20))
        self.assertFalse(set(sp.train) & set(sp.selection))
        self.assertFalse(set(sp.train) & set(sp.public_reserved))
        self.assertFalse(set(sp.selection) & set(sp.public_reserved))
        for pair in ((1, 1), (1, 11), (1, 2), (2, 1)):
            self.assertIn(pair, sp.train)

    def test_anchor_coefficients_reconstruct_every_mod12_law(self):
        for u in range(12):
            for v in range(12):
                for c in range(12):
                    anchors = tuple(
                        (pair, mod_value(u, v, c, *pair)) for pair in ANCHORS)
                    self.assertEqual(infer_coefficients(anchors), (u, v, c))
                    self.assertEqual(infer_coefficients(tuple(reversed(anchors))),
                                     (u, v, c))

    def test_all_train_and_selection_queries_are_non_anchor(self):
        split = coefficient_split()
        for phase, pairs in (("train", split.train),
                             ("selection", split.selection)):
            for u, v in pairs:
                for c in range(12):
                    for replica in REPLICAS:
                        row = make_case(u, v, c, replica,
                                        "abcdefghijkl", phase, split)
                        self.assertEqual(len(row["prompt"]), 21)
                        self.assertTrue(row["prompt"].startswith("~?|"))
                        self.assertNotIn(row["query_pair"], ANCHORS)
                        self.assertEqual(row["oracle_coefficients"], (u, v, c))
                        self.assertEqual(row["target"],
                                         "abcdefghijkl"[mod_value(
                                             u, v, c, *row["query_pair"])])

    def test_four_query_replicas_have_distinct_prompts_per_law(self):
        sp = coefficient_split()
        for phase, pairs in (("train", sp.train), ("selection", sp.selection)):
            for u, v in pairs:
                for c in range(12):
                    cases = [make_case(u, v, c, replica,
                                       "abcdefghijkl", phase, sp)
                             for replica in REPLICAS]
                    self.assertEqual(len({r["query_pair"] for r in cases}), 4)
                    self.assertEqual(len({r["prompt"] for r in cases}), 4)

    def test_controls_and_counts_are_explicitly_non_neural(self):
        r = audit()
        self.assertEqual(r["candidate_rule_count"], 1728)
        self.assertEqual(r["rows"], {"train": 5184, "selection": 768})
        self.assertEqual(r["symbolic_basis_oracle_correct"], r["rows"])
        self.assertEqual(r["duplicate_prompts"], {"train": 0, "selection": 0})
        self.assertEqual(r["cross_phase_exact_prompt_overlap"], 0)
        self.assertEqual(r["known_original_five_rule_library_selection_coverage"], 0)
        self.assertEqual(r["last_demo_copy_correct"], {"train": 648, "selection": 96})
        self.assertTrue(r["selection_rule_shapes_absent_from_all_training"])
        self.assertFalse(r["cryptographically_sealed_terminal"])
        self.assertFalse(r["training_authorized"])
        self.assertFalse(r["model_initialized"])
        self.assertEqual(r["optimizer_steps"], 0)

    def test_reserved_scoring_is_forbidden(self):
        sp = coefficient_split()
        u, v = sp.public_reserved[0]
        with self.assertRaisesRegex(ValueError, "NO_PUBLIC_RESERVED_EVALUATION"):
            make_case(u, v, 0, 0, "abcdefghijkl", "reserved", sp)
        with self.assertRaisesRegex(ValueError, "COEFFICIENT_PAIR_NOT_IN_PHASE"):
            make_case(u, v, 0, 0, "abcdefghijkl", "train", sp)

    def test_bad_coefficients_and_anchor_observations_rejected(self):
        with self.assertRaises(ValueError):
            mod_value(True, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            mod_value(12, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            infer_coefficients((((0, 0), 0), ((1, 0), 1)))
        with self.assertRaises(ValueError):
            infer_coefficients((((0, 0), 0), ((0, 0), 0), ((0, 1), 2)))
        with self.assertRaises(ValueError):
            query_pair(1, 1, 0, 4)


if __name__ == "__main__":
    unittest.main()
