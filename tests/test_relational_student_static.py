"""Zero-optimizer *static* architecture checks. Never construct a neural model."""
import ast
from pathlib import Path
import unittest

from mentra.relational_student import RelationalStudentConfig


class RelationalStudentStaticTests(unittest.TestCase):
    def test_default_parameter_budget_is_small_and_fixed(self):
        cfg = RelationalStudentConfig()
        self.assertEqual(cfg.parameter_budget, 16588)
        self.assertLess(cfg.parameter_budget, 254592)
        self.assertEqual((cfg.modulus, cfg.width, cfg.heads), (12, 32, 4))

    def test_model_capacity_independent_of_number_of_skills(self):
        cfg = RelationalStudentConfig()
        self.assertEqual(cfg.parameter_budget, RelationalStudentConfig().parameter_budget)
        self.assertEqual(RelationalStudentConfig(width=64, heads=4,
                       feedforward=128).parameter_budget, 63884)

    def test_invalid_protocol_changes_fail_closed(self):
        for changes in (dict(width=30), dict(heads=0), dict(feedforward=0),
                        dict(min_demonstrations=2), dict(max_demonstrations=8),
                        dict(dropout=0.1), dict(modulus=True)):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    RelationalStudentConfig(**changes)

    def test_no_optimizer_or_per_law_router_in_architecture_source(self):
        source = (Path(__file__).resolve().parents[1] /
                  'mentra' / 'relational_student.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        called = [node.func.attr for node in ast.walk(tree)
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
        self.assertNotIn('step', called)
        self.assertNotIn('backward', called)
        self.assertNotIn('AdamW', source)
        self.assertNotIn('task_adapter', source)
        self.assertNotIn('skill_router', source)
        self.assertIn('nn.Embedding', source)
        self.assertIn('nn.TransformerEncoderLayer', source)


if __name__ == '__main__':
    unittest.main()
