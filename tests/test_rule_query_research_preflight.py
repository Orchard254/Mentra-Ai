"""No-optimizer regression checks for prospective query and orbit preflights."""
import unittest

from mentra.architecture_feasibility import read_contract
from mentra.pair_query_probe_preflight import (
    DEMO_COUNTS, REPLICAS, audit, build_rows, correct_target, make_case, partition
)
from mentra.recurrence_orbit_feasibility import (
    audit as orbit_audit, orbit, repeated_target_visible
)


class OrbitFeasibilityTests(unittest.TestCase):
    def test_exhaustive_frozen_mod12_bounds(self):
        result = orbit_audit()
        bounds = {
            "S02": (24, 0, 24), "S04": (24, 0, 24),
            "S06": (8, 0, 8), "S08": (6, 2, 8),
            "S10": (8, 0, 8),
        }
        self.assertEqual(len(result["skills"]), 5)
        for row in result["skills"]:
            with self.subTest(row=row["skill"]):
                self.assertEqual(
                    (row["max_cycle_length"], row["max_transient_length"],
                     row["max_unique_states_before_repeat"]), bounds[row["skill"]])
                self.assertEqual(row["domain_state_count"], 144)
                self.assertEqual(row["T2_selection_cases"], 256)
                self.assertEqual(row["T2_prior_identical_transition_and_answer_visible"], 256)
                self.assertEqual(row["T2_in_context_lookup_coverage"], 1.0)
        self.assertFalse(result["sealed_cases_inspected"])
        self.assertEqual(result["optimizer_steps"], 0)

    def test_exact_context_reuse_requires_seen_state_and_output(self):
        self.assertTrue(repeated_target_visible("abababab"))
        self.assertFalse(repeated_target_visible("abc"))
        self.assertFalse(repeated_target_visible("abcdefg"))
        with self.assertRaises(ValueError):
            repeated_target_visible("ab")

    def test_periodic_and_transient_differ(self):
        # S08's (2a+b)%12 recurrence may enter a short cycle after transient.
        r = orbit("weighted_ba", 0, 1)
        self.assertTrue(r["unique_states_before_repetition"] >= r["cycle_length"])
        self.assertTrue(r["unique_states_before_repetition"] <= 8)


class PairQueryFeasibilityTests(unittest.TestCase):
    def test_disjoint_pair_partitions_and_all_12_symbols_exposed(self):
        spec = read_contract()
        for skill in spec["skills"]:
            if skill["family"] != "modular_recurrence":
                continue
            split = partition(skill["id"], spec["data"]["alphabet"])
            self.assertEqual([len(split.train), len(split.selection), len(split.sealed)],
                             [108, 16, 20])
            self.assertEqual(set("".join(split.train)), set(spec["data"]["alphabet"]))
            self.assertFalse(set(split.train) & set(split.selection))
            self.assertFalse(set(split.train) & set(split.sealed))
            self.assertFalse(set(split.selection) & set(split.sealed))

    def test_training_never_exposes_selection_as_query_or_demonstration(self):
        spec = read_contract()
        alphabet = spec["data"]["alphabet"]
        for skill in spec["skills"]:
            if skill["family"] != "modular_recurrence":
                continue
            train = build_rows(skill, alphabet, "train")
            select = build_rows(skill, alphabet, "selection")
            held_queries = {x["query_pair"] for x in select}
            self.assertEqual(len(train), 432)
            self.assertEqual(len(select), 64)
            for row in train + select:
                self.assertFalse(set(row["demo_pairs"]) & held_queries)
                self.assertTrue(row["input_positions"] < 64)
                self.assertEqual(len(row["demo_pairs"]), row["demo_count"])
                self.assertEqual(row["target"], correct_target(skill, row["query_pair"], alphabet))
                self.assertEqual(row["prompt"][0:2], "~" + skill["cue"])
                self.assertTrue(row["prompt"].endswith(row["query_pair"] + ">"))
            self.assertFalse({r["query_pair"] for r in train} & held_queries)

    def test_sealed_case_construction_fails_closed(self):
        spec = read_contract()
        skill = next(x for x in spec["skills"] if x["id"] == "S02")
        split = partition(skill["id"], spec["data"]["alphabet"])
        with self.assertRaises(ValueError):
            build_rows(skill, spec["data"]["alphabet"], "sealed")
        with self.assertRaises(ValueError):
            make_case(skill, spec["data"]["alphabet"], split,
                      "sealed", split.sealed[0], 2, 0)
        with self.assertRaises(ValueError):
            make_case(skill, spec["data"]["alphabet"], split,
                      "selection", split.train[0], 2, 0)

    def test_all_five_rules_have_query_consistency(self):
        spec = read_contract()
        alphabet = spec["data"]["alphabet"]
        expectation = {"S02": "b", "S04": "l", "S06": "c", "S08": "b", "S10": "d"}
        for skill in spec["skills"]:
            if skill["id"] in expectation:
                self.assertEqual(correct_target(skill, "ab", alphabet),
                                 expectation[skill["id"]])

    def test_audit_controls_are_non_neural_and_fail_closed(self):
        result = audit()
        self.assertEqual(len(result["skills"]), 5)
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertFalse(result["training_authorized"])
        self.assertFalse(result["model_initialized"])
        self.assertFalse(result["sealed_cases_scored"])
        for skill in result["skills"]:
            self.assertEqual(skill["lookup_available_on_selection"], 0)
            self.assertFalse(skill["evaluation_query_repeated_in_any_training_example"])
            self.assertFalse(skill["evaluation_query_shown_in_own_demos"])
            self.assertEqual(skill["generator_analytic_formula_accuracy"], 1.0)
            self.assertLess(skill["majority_label_selection_accuracy"], .95)
            self.assertLess(skill["copy_last_demo_selection_accuracy"], .95)
            self.assertEqual(skill["input_lengths"], [16, 36])
            self.assertEqual(skill["demo_counts"], list(DEMO_COUNTS))
            self.assertEqual(
                skill["neutral_cue_identifiability_structural_only"]["6"]
                ["unique_rule_demonstration_sets"], 32)
        two_demo_expected = {"S02": 30, "S04": 26, "S06": 29, "S08": 31, "S10": 32}
        self.assertEqual({
            skill["skill"]:
                skill["neutral_cue_identifiability_structural_only"]["2"]
                ["unique_rule_demonstration_sets"]
            for skill in result["skills"]
        }, two_demo_expected)


if __name__ == "__main__":
    unittest.main()
