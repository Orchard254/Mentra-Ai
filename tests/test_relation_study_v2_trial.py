"""Read-only trial and accounting guards; never constructs a model/optimizer."""
from dataclasses import replace
import unittest

from mentra.relation_study_v2 import split
from mentra.relation_study_v2_trial import (
    CostRecord, TrainCaseKey, TrialProposal, canonical_train_case,
    planned_epoch, planned_batches, proposed_costs, start_training, study_receipt, train_keys,
)


class TrialStudyContractTests(unittest.TestCase):
    def test_complete_train_grid_never_uses_selection_laws(self):
        keys = train_keys()
        part = split()
        self.assertEqual(len(keys), 10368)
        self.assertEqual(len(set(keys)), len(keys))
        self.assertTrue(all((key.u, key.v) in part.train for key in keys))
        self.assertFalse(any((key.u, key.v) in part.selection for key in keys))
        self.assertFalse(any((key.u, key.v) in part.public_reserved for key in keys))
        self.assertFalse(any(key.geometry.startswith('h') for key in keys))

    def test_per_seed_epoch_deterministic_permutations_not_resampling(self):
        baseline = train_keys()
        first = planned_epoch(5201, 0)
        second = planned_epoch(5201, 1)
        other_seed = planned_epoch(5202, 0)
        self.assertEqual(first, planned_epoch(5201, 0))
        self.assertEqual(set(first), set(baseline))
        self.assertEqual(set(second), set(baseline))
        self.assertEqual(set(other_seed), set(baseline))
        self.assertNotEqual(first[:12], second[:12])
        self.assertNotEqual(first[:12], other_seed[:12])
        with self.assertRaises(ValueError):
            planned_epoch(999, 0)
        with self.assertRaises(ValueError):
            planned_epoch(5201, 8)
        with self.assertRaises(ValueError):
            planned_epoch(True, 0)

    def test_optimizer_batch_proposals_are_rectangular_and_paired(self):
        groups = planned_batches(5201, 0)
        self.assertEqual(len(groups), 162)
        self.assertEqual(sum(len(batch) for batch in groups), 10368)
        self.assertEqual({len(batch) for batch in groups}, {64})
        self.assertEqual(sorted([batch[0].demonstrations for batch in groups]).count(3), 81)
        self.assertEqual(sorted([batch[0].demonstrations for batch in groups]).count(6), 81)
        self.assertTrue(all(len({x.demonstrations for x in batch}) == 1 for batch in groups))
        self.assertEqual(groups, planned_batches(5201, 0))
        self.assertNotEqual(groups, planned_batches(5201, 1))
        self.assertNotEqual(groups, planned_batches(5202, 0))
        self.assertEqual(tuple(x for batch in groups for x in batch), planned_epoch(5201, 0))


    def test_control_plane_key_fails_closed_for_heldout_laws(self):
        part = split()
        for forbidden in (part.selection[0], part.public_reserved[0]):
            with self.assertRaises(PermissionError):
                canonical_train_case(TrainCaseKey(*forbidden, 0, 'g0', 3))
        with self.assertRaises(PermissionError):
            canonical_train_case(TrainCaseKey(*part.train[0], 0, 'h0', 3))
        with self.assertRaises(TypeError):
            canonical_train_case({'u': 1, 'v': 1})
        case = canonical_train_case(train_keys()[0])
        self.assertEqual(case.phase, 'train')

    def test_no_opt_in_via_boolean_environment_or_unrelated_owner_token(self):
        with self.assertRaises(PermissionError):
            TrialProposal(owner_approved=True)
        with self.assertRaises(PermissionError):
            TrialProposal(training_authorized=True)
        with self.assertRaises(PermissionError):
            TrialProposal(optimizer='AdamW')
        with self.assertRaises(PermissionError):
            TrialProposal(terminal_is_private=True)
        with self.assertRaises(ValueError):
            TrialProposal(batch_size=32)
        with self.assertRaisesRegex(PermissionError, 'OWNER_APPROVAL'):
            start_training('OWNER_APPROVED_FOUNDATION_V1_BASELINE', True)

    def test_costs_are_proposals_not_observed_training(self):
        cost = proposed_costs()
        self.assertEqual(cost['candidate_train_rows_per_epoch'], 10368)
        self.assertEqual(cost['candidate_exposures_per_training_arm_per_seed'], 82944)
        self.assertEqual(cost['candidate_optimizer_steps_per_training_arm_per_seed'], 1296)
        self.assertEqual(cost['development_known_layout_rows'], 768)
        self.assertEqual(cost['development_new_layout_rows'], 768)
        self.assertEqual(cost['status'], 'PROPOSED_MAXIMUM_NOT_OBSERVED')

    def test_pretraining_never_disappears_from_cumulative_cost(self):
        ledger = CostRecord(100, 4, 20, 2, 9, 60, 16588)
        totals = ledger.totals()
        self.assertEqual(totals['cumulative_optimizer_examples'], 120)
        self.assertEqual(totals['cumulative_optimizer_steps'], 6)
        self.assertEqual(totals['non_optimizer_predictions'], 69)
        self.assertTrue(totals['pretraining_is_counted'])
        with self.assertRaises(ValueError):
            replace(ledger, adaptation_examples=-1)
        with self.assertRaises(ValueError):
            replace(ledger, pretraining_steps=True)

    def test_receipt_has_no_fake_executed_training_or_sealed_terminal(self):
        r = study_receipt()
        self.assertEqual(len(r['source_sha256']), 64)
        self.assertEqual(len(r['train_key_order_sha256']), 64)
        self.assertEqual(r['optimizer_steps_executed'], 0)
        self.assertFalse(r['model_initialization_executed'])
        self.assertFalse(r['sealed_test_exists'])
        self.assertFalse(r['next_stage_continual_learning_approved'])
        self.assertEqual(r['train_pair_count'], 108)
        self.assertEqual(r['dev_pair_count'], 16)
        self.assertEqual(r['random_seed_ids_exploratory_only'], [5201, 5202, 5203, 5204, 5205])


if __name__ == '__main__':
    unittest.main()
