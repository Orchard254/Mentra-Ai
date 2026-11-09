"""CPU batch pairing and no-gradient provenance tests."""
import unittest

import torch

from mentra.relation_study_v2_controls import shuffled_target_control
from mentra.relation_study_v2_dryrun import (
    _make_pair, paired_epoch, paired_epoch_audit,
)
from mentra.relation_study_v2_trial import TrainCaseKey, planned_batches


class V2PairedPreflightTests(unittest.TestCase):
    def test_same_inputs_with_two_separate_label_tensors(self):
        seed, epoch = 5201, 0
        candidate = next(paired_epoch(seed, epoch))
        features, query = candidate.model_inputs()
        self.assertEqual(tuple(features.shape), (64, candidate.keys[0].demonstrations, 3))
        self.assertEqual(tuple(query.shape), (64, 2))
        self.assertEqual(tuple(candidate.source_targets().shape), (64,))
        self.assertEqual(tuple(candidate.corrupted_targets().shape), (64,))
        self.assertEqual(len(candidate.model_inputs()), 2)
        self.assertTrue(torch.equal(features, candidate.batch.demonstrations))
        self.assertTrue(torch.equal(query, candidate.batch.queries))
        control = shuffled_target_control(seed)
        expected = torch.tensor([control.for_key(k)
                                 for k in candidate.keys], dtype=torch.long)
        self.assertTrue(torch.equal(candidate.corrupted_targets(), expected))

    def test_paired_data_order_is_deterministic(self):
        first = next(paired_epoch(5201, 0))
        repeat = next(paired_epoch(5201, 0))
        self.assertEqual(first.keys, repeat.keys)
        for a, b in zip(first.model_inputs(), repeat.model_inputs()):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(first.corrupted_targets(), repeat.corrupted_targets()))
        self.assertNotEqual(first.keys, next(paired_epoch(5202, 0)).keys)

    def test_mismatched_seed_and_invalid_batch_fail_closed(self):
        keys = planned_batches(5201, 0)[0]
        ctrl = shuffled_target_control(5202)
        with self.assertRaisesRegex(AssertionError, "CORRUPTION_SEED_MISMATCH"):
            _make_pair(keys, 5201, 0, ctrl)
        with self.assertRaisesRegex(AssertionError, "INVALID_PAIRED_BATCH_SHAPE"):
            _make_pair(keys[:63], 5202, 0, ctrl)
        with self.assertRaises(ValueError):
            next(paired_epoch(999, 0))
        with self.assertRaises(ValueError):
            next(paired_epoch(5201, 8))

    def test_one_complete_epoch_all_inputs_and_labels_checked(self):
        report = paired_epoch_audit(5201, 0)
        self.assertEqual(report["status"], "FULL_PAIRED_EPOCH_DATA_PREFLIGHT_PASS")
        self.assertEqual(report["proposed_batches"], 162)
        self.assertEqual(report["distinct_train_cases"], 10368)
        self.assertEqual(report["demo_count_histogram"], {3: 5184, 6: 5184})
        self.assertEqual(report["different_query_target_labels"], 9482)
        self.assertTrue(report["class_histograms_match_across_8_strata"])
        self.assertEqual(report["optimizer_steps_executed"], 0)
        self.assertEqual(report["model_forward_calls"], 0)
        self.assertEqual(report["terminal_examples_evaluated"], 0)
        self.assertEqual(len(report["input_tensors_sha256"]), 64)
        self.assertEqual(len(report["ordered_case_keys_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
