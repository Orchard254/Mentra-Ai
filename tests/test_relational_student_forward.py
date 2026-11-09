"""CPU-only architectural smoke tests. ZERO training and ZERO optimizer steps.

This test module constructs the untrained network and performs inference-only
forward passes. It is not a learning experiment and never scores accuracy.
"""
import unittest

import torch

from mentra.relational_student import RelationalStudentConfig, SharedRelationalStudent
from mentra.shared_relation_inducer import Relation, deterministic_episode


class SharedRelationalStudentForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(739)
        cls.model = SharedRelationalStudent(RelationalStudentConfig()).cpu().eval()
        cls.before = {name: value.detach().clone()
                      for name, value in cls.model.state_dict().items()}

    @staticmethod
    def _examples(count):
        laws = (Relation(1, 1, 0), Relation(2, 1, 5), Relation(11, 0, 3))
        demonstrations, queries = [], []
        for law in laws:
            demos, pair, _ = deterministic_episode(law, 'forward-smoke',
                                                    demonstration_count=count)
            demonstrations.append([[d.a, d.b, d.answer] for d in demos])
            queries.append(pair)
        return (torch.tensor(demonstrations, dtype=torch.long),
                torch.tensor(queries, dtype=torch.long))

    def test_exact_model_capacity_and_no_task_specific_parameters(self):
        cfg = self.model.config
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 16588)
        self.assertEqual(cfg.parameter_budget, 16588)
        names = list(dict(self.model.named_parameters()))
        self.assertFalse(any('skill_' in name or 'adapter_' in name
                             for name in names))

    def test_three_and_six_demo_batches_output_finite_logits(self):
        with torch.inference_mode():
            for count in (3, 6):
                with self.subTest(count=count):
                    demos, query = self._examples(count)
                    logits = self.model(demos, query)
                    self.assertEqual(tuple(logits.shape), (3, 12))
                    self.assertTrue(torch.isfinite(logits).all().item())
                    self.assertFalse(logits.requires_grad)

    def test_demonstration_permutation_invariant(self):
        demos, query = self._examples(6)
        with torch.inference_mode():
            reference = self.model(demos, query)
            for indices in ([5, 3, 1, 4, 0, 2], [1, 0, 2, 5, 4, 3]):
                changed = self.model(demos[:, indices, :], query)
                torch.testing.assert_close(changed, reference, rtol=1e-5, atol=1e-6)

    def test_input_shape_dtype_and_domain_guards(self):
        demos, query = self._examples(6)
        with torch.inference_mode():
            for bad, q in ((demos[:, :2, :], query),
                           (demos[:, :6, :2], query),
                           (demos, query[:2]),
                           (demos.unsqueeze(0), query)):
                with self.assertRaises(ValueError):
                    self.model(bad, q)
            with self.assertRaises(TypeError):
                self.model(demos, query.float())
            with self.assertRaises(TypeError):
                self.model(demos.float(), query)
            with self.assertRaises(ValueError):
                self.model(demos, query + 12)
            corrupt = demos.clone()
            corrupt[0, 0, 0] = -1
            with self.assertRaises(ValueError):
                self.model(corrupt, query)

    def test_forward_pass_does_not_mutate_parameters_or_buffers(self):
        demos, query = self._examples(6)
        with torch.inference_mode():
            self.model(demos, query)
        for name, after in self.model.state_dict().items():
            self.assertTrue(torch.equal(after, self.before[name]), msg=name)

    def test_same_seed_reproduces_initial_logits(self):
        demos, query = self._examples(3)
        torch.manual_seed(1234)
        one = SharedRelationalStudent().eval()
        torch.manual_seed(1234)
        two = SharedRelationalStudent().eval()
        with torch.inference_mode():
            a = one(demos, query)
            b = two(demos, query)
        self.assertTrue(torch.equal(a, b))


if __name__ == '__main__':
    unittest.main()
