"""Proof obligations for the neutral-cue, global-pair holdout preflight.

Tests use only Python's standard library and deterministic Foundation source
generators; they never load PyTorch, build a model, run an optimizer or score
any real sealed terminal tests.
"""
import unittest

from mentra.architecture_feasibility import read_contract
from mentra.neutral_rule_probe_preflight import (
    DEMONSTRATIONS, audit, construct_row, global_split, matching_rules,
)


class NeutralRuleProbeFeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.spec = read_contract()
        self.alphabet = self.spec["data"]["alphabet"]
        self.split = global_split(self.alphabet)
        self.rules = tuple(rule for rule in self.spec["skills"]
                           if rule["family"] == "modular_recurrence")

    def test_shared_heldout_pairs_are_absent_from_all_training_pairs(self):
        self.assertEqual((len(self.split.train), len(self.split.selection),
                          len(self.split.public_reserved)), (108, 16, 20))
        self.assertEqual(set("".join(self.split.train)), set(self.alphabet))
        self.assertFalse(set(self.split.train) & set(self.split.selection))
        self.assertFalse(set(self.split.train) & set(self.split.public_reserved))
        self.assertFalse(set(self.split.selection) & set(self.split.public_reserved))

    def test_every_six_demo_case_identifies_one_known_operation(self):
        for skill in self.rules:
            for phase, queries in (("train", self.split.train),
                                   ("selection", self.split.selection)):
                for query in queries:
                    for replica in (0, 1):
                        row = construct_row(skill, query, phase, replica,
                                            self.split, self.rules, self.alphabet)
                        self.assertEqual(
                            matching_rules(row["demonstrations"], self.rules, self.alphabet),
                            (skill["id"],))
                        self.assertTrue(row["prompt"].startswith("~?|"))
                        self.assertEqual(len(row["demonstrations"]), DEMONSTRATIONS)
                        self.assertEqual(len(row["prompt"]), 36)
                        self.assertNotIn(query, [p for p, _ in row["demonstrations"]])
                        self.assertTrue(set(p for p, _ in row["demonstrations"])
                                        <= set(self.split.train))

    def test_attempt_to_open_reserved_query_is_rejected(self):
        skill = self.rules[0]
        with self.assertRaisesRegex(ValueError, "NO_RESERVED_OR_UNREGISTERED_PHASE"):
            construct_row(skill, self.split.public_reserved[0], "reserved", 0,
                          self.split, self.rules, self.alphabet)
        with self.assertRaisesRegex(ValueError, "QUERY_OUTSIDE_PHASE"):
            construct_row(skill, self.split.selection[0], "train", 0,
                          self.split, self.rules, self.alphabet)
        with self.assertRaisesRegex(ValueError, "INVALID_REPLICA"):
            construct_row(skill, self.split.train[0], "train", 2,
                          self.split, self.rules, self.alphabet)

    def test_untrained_five_rule_symbolic_oracle_is_perfect(self):
        result = audit()
        self.assertEqual(result["train_rows"], 1080)
        self.assertEqual(result["selection_rows"], 160)
        self.assertEqual(result["symbolic_five_rule_oracle_correct"], 160)
        self.assertEqual(result["symbolic_five_rule_oracle_total"], 160)
        self.assertEqual(result["symbolic_five_rule_oracle_accuracy"], 1.0)
        self.assertTrue(result["frozen_rule_library_required_by_oracle"])
        self.assertTrue(result["selection_query_never_trained_as_any_rule"])
        self.assertTrue(result["selection_query_never_shown_in_any_demonstration"])

    def test_neither_training_nor_genuinely_sealed_validation_is_claimed(self):
        result = audit()
        self.assertFalse(result["training_authorized"])
        self.assertFalse(result["model_initialized"])
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertFalse(result["terminal_test_is_cryptographically_sealed"])


if __name__ == "__main__":
    unittest.main()
