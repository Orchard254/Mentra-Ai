"""Lookup control for current Foundation recurrence selection sets: zero model steps."""
import unittest

from mentra.transition_coverage_feasibility import audit, audit_recurrence, _training_lookup
from mentra.architecture_feasibility import read_contract


class TransitionCoverageFeasibilityTests(unittest.TestCase):
    def test_train_support_covers_all_existing_recurrence_selection_states(self):
        out = audit()
        self.assertTrue(out["all_recurrence_skills_fully_covered"])
        self.assertFalse(out["sealed_keys_scored"])
        self.assertEqual(len(out["recurrence_skills"]), 5)
        for skill in out["recurrence_skills"]:
            for name in ("T1", "T2"):
                with self.subTest(skill=skill["skill"], split=name):
                    self.assertEqual(skill[name]["lookup_coverage_fraction"], 1.0)
                    self.assertEqual(skill[name]["unseen_two_back_contexts"], [])

    def test_expected_reachable_state_count_regression(self):
        # Counts from independent mathematical enumeration of frozen splits.
        counts = {s["skill"]: s["training_support_two_back_pairs"]
                  for s in audit()["recurrence_skills"]}
        self.assertEqual(counts, {
            "S02": 143, "S04": 143, "S06": 142, "S08": 36, "S10": 144
        })

    def test_no_model_training_or_sealed_evaluation(self):
        out = audit()
        self.assertFalse(out["model_initialized"])
        self.assertEqual(out["optimizer_steps"], 0)
        self.assertFalse(out["training_authorized"])
        self.assertEqual(out["source"], "FROZEN_FOUNDATION_V1_GENERATORS_AND_TRAIN_START_KEYS")

    def test_invalid_family_rejected(self):
        spec = read_contract()
        s01 = next(s for s in spec["skills"] if s["id"] == "S01")
        with self.assertRaisesRegex(ValueError, "ONLY_TWO_BACK_RECURRENCE_SUPPORTED"):
            _training_lookup(s01, ("ab",), 24)


if __name__ == "__main__":
    unittest.main()
