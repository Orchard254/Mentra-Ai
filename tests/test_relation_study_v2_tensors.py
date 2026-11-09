"""No-gradient, no-training test of the V2 data-to-model boundary."""
from dataclasses import replace
import unittest

import torch

from mentra.relation_study_v2 import make_case, split
from mentra.relation_study_v2_tensors import make_inference_batch
from mentra.relational_student import SharedRelationalStudent


class RelationStudyV2TensorTests(unittest.TestCase):
    def setUp(self):
        s = split()
        self.train_pair = s.train[0]
        self.selection_pair = s.selection[0]

    def test_valid_cases_map_to_exact_forward_shapes(self):
        torch.manual_seed(4)
        model = SharedRelationalStudent().eval()
        for n in (3, 6):
            with self.subTest(demos=n):
                examples = [make_case('train', (*self.train_pair, c), 'g0', n)
                            for c in (0, 2, 5)]
                batch = make_inference_batch(examples, phase='train')
                demos, q = batch.model_inputs()
                self.assertEqual(tuple(demos.shape), (3, n, 3))
                self.assertEqual(tuple(q.shape), (3, 2))
                self.assertEqual(tuple(batch.reference_targets().shape), (3,))
                self.assertTrue(all(t.dtype == torch.long
                                    for t in (demos, q, batch.reference_targets())))
                with torch.inference_mode():
                    scores = model(demos, q)
                self.assertEqual(tuple(scores.shape), (3, 12))
                self.assertTrue(torch.isfinite(scores).all().item())
                self.assertFalse(scores.requires_grad)

    def test_noncanonical_label_and_demonstration_are_rejected(self):
        row = make_case('train', (*self.train_pair, 0), 'g0', 3)
        with self.assertRaisesRegex(AssertionError, 'TAMPERED_OR_NONCANONICAL'):
            make_inference_batch([replace(row, answer=(row.answer+1)%12)], 'train')
        with self.assertRaisesRegex(AssertionError, 'TAMPERED_OR_NONCANONICAL'):
            make_inference_batch([replace(row, query=(0, 0))], 'train')

    def test_selection_and_train_batches_never_mix(self):
        x = make_case('train', (*self.train_pair, 0), 'g0', 3)
        y = make_case('selection', (*self.selection_pair, 0), 'g0', 3)
        with self.assertRaisesRegex(PermissionError, 'CROSS_PHASE'):
            make_inference_batch([x, y], 'train')
        with self.assertRaisesRegex(PermissionError, 'RESERVED_OR_UNREGISTERED'):
            make_inference_batch([x], 'public_reserved')
        with self.assertRaisesRegex(ValueError, 'MIXED_DEMONSTRATION'):
            make_inference_batch([x, make_case('train', (*self.train_pair, 0), 'g1', 6)], 'train')

    def test_empty_case_collection_and_untrusted_type_fail(self):
        with self.assertRaises(ValueError):
            make_inference_batch([], 'train')
        with self.assertRaises(PermissionError):
            make_inference_batch([object()], 'train')

    def test_model_inputs_exclude_target_even_if_reference_changes(self):
        c = make_case('selection', (*self.selection_pair, 1), 'g0', 3)
        b = make_inference_batch([c], 'selection')
        inputs = b.model_inputs()
        self.assertEqual(len(inputs), 2)
        self.assertEqual(len(b.reference_targets()), 1)
        self.assertTrue(all(t.ndim in (2, 3) for t in inputs))


if __name__ == '__main__':
    unittest.main()
