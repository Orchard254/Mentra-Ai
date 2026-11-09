"""Source-data feasibility checks only: no weights, models, optimizer, or sealed scoring."""
import unittest

from mentra.understanding_probe_feasibility import audit, audit_skill
from mentra.architecture_feasibility import read_contract


class UnderstandingProbeFeasibilityTests(unittest.TestCase):
    def test_frozen_split_has_no_unseen_symbols_for_any_skill(self):
        result = audit()
        self.assertEqual(result["unseen_symbol_valid_skills"], 0)
        self.assertEqual(len(result["per_skill"]), 10)
        self.assertTrue(all(
            row["distinct_symbols_in_train_starts"] == 12 and
            row["new_symbols_in_selection_vs_training"] == ""
            for row in result["per_skill"]))

    def test_task_identity_is_explicit_and_unique(self):
        result = audit()
        self.assertEqual(result["distinct_task_cues"], 10)
        self.assertEqual(len({r["task_aware_cue"] for r in result["per_skill"]}), 10)

    def test_length_and_position_are_different_properties(self):
        result = audit()
        self.assertTrue(result["T2_length_generalization_relative_to_train_max"])
        self.assertFalse(result["T2_position_shift_possible_at_every_length"])
        self.assertTrue(all(
            row["T2_lengths_with_no_possible_absolute_position_shift"] == [63]
            and row["max_T2_offset_at_shortest_long_length"] == 15
            for row in result["per_skill"]))

    def test_excluding_symbols_only_from_recurrence_start_is_insufficient(self):
        result = audit()
        witness = result["recurrence_symbol_closure_counterexample"]
        self.assertEqual(witness["start"], "ef")
        self.assertEqual(witness["first_three_generated_symbols"], "efj")
        self.assertNotIn("j", witness["start"])

    def test_no_training_or_baseline_implication(self):
        result = audit()
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertFalse(result["model_initialized"])
        self.assertFalse(result["training_authorized"])
        self.assertEqual(result["genuine_rule_composition_rows_in_current_generator"], 0)

    def test_read_contract_has_unchanged_primary_chain(self):
        spec = read_contract()
        self.assertEqual(spec["chain"]["primary"],
                         ["S01", "S02", "S03", "S04", "S05"])
        self.assertFalse(spec["infrastructure"]["default_run_authorized"])


if __name__ == "__main__":
    unittest.main()
