"""Zero-optimizer static research checks; no model or training imports."""
import unittest

from mentra.architecture_feasibility import adapter_parameters, budget, model_parameters


CONFIG = {
    "vocab_size": 256,
    "context_size": 64,
    "n_layers": 2,
    "n_heads": 4,
    "d_model": 96,
}


class StaticArchitectureFeasibilityTests(unittest.TestCase):
    def test_existing_tied_head_architecture_exact_parameter_count(self):
        self.assertEqual(model_parameters(CONFIG), 254592)

    def test_qv_rank_four_capacity(self):
        self.assertEqual(adapter_parameters(CONFIG, 4, "qv"), 3072)
        result = budget(CONFIG, 4, "qv", 5)
        self.assertEqual(result["total_new_adapter_parameters"], 12288)
        self.assertEqual(result["total_parameters_after_skills"], 266880)
        self.assertFalse(result["training_authorized"])

    def test_all_linear_rank_four_capacity(self):
        self.assertEqual(adapter_parameters(CONFIG, 4, "all_linear"), 12288)
        result = budget(CONFIG, 4, "all_linear", 5)
        self.assertEqual(result["total_new_adapter_parameters"], 49152)
        self.assertEqual(result["total_parameters_after_skills"], 303744)
        self.assertFalse(result["training_authorized"])

    def test_first_skill_uses_no_new_adapter(self):
        result = budget(CONFIG, 8, "all_linear", 1)
        self.assertEqual(result["total_new_adapter_parameters"], 0)
        self.assertEqual(result["total_parameters_after_skills"], 254592)

    def test_more_rank_means_more_slots(self):
        self.assertEqual(adapter_parameters(CONFIG, 8, "qv"),
                         2 * adapter_parameters(CONFIG, 4, "qv"))

    def test_invalid_specifications_fail_closed(self):
        for invalid in (0, -1, True, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    adapter_parameters(CONFIG, invalid, "qv")
        for invalid in (0, -1, True, 1.5):
            with self.subTest(skills=invalid):
                with self.assertRaises(ValueError):
                    budget(CONFIG, 4, "qv", invalid)
        with self.assertRaises(ValueError):
            adapter_parameters(CONFIG, 4, "unrecognized")


if __name__ == "__main__":
    unittest.main()
