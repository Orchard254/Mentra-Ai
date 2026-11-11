"""Protect read-only V47 diagnostic from fabricated transfer-learning claims."""
import unittest
import torch
from scripts.probe_v47_reversed_readability_dev import probe_seed, hidden
from mentra.native_relational_chain import RoutedMentra, digest


class ReversedReadabilityDevTests(unittest.TestCase):
    def test_protected_and_unknown_seeds_rejected(self):
        for seed in (64801,64802,64805,64806,0,3,64704):
            with self.assertRaisesRegex(ValueError,'ONLY_HISTORICAL_DEVELOPMENT_SEEDS'):
                probe_seed(seed)

    def test_input_transform_does_not_learn_from_truth(self):
        torch.set_num_threads(2)
        m=RoutedMentra(64701)
        m.add_route(64701,0)
        before=digest(m.native.parameters())
        tokens=torch.tensor([[1,2,16,24,18,4,6,8]],dtype=torch.long)
        z=hidden(m,tokens)
        self.assertEqual(tuple(z.shape),(1,8,24))
        self.assertEqual(digest(m.native.parameters()),before)

    def test_diagnostic_uses_true_labels_only_in_separate_probe(self):
        result=probe_seed(64701)
        self.assertEqual(result['positions'],[6,4,2,1])
        self.assertFalse(result['native_source_weights_changed_by_probe'])
        self.assertEqual(result['true_factor_bits_entered_operational_gradients'],0)
        self.assertEqual(result['true_factor_bits_for_ridge_training_only'],1024)
        self.assertEqual(result['arms']['pretrained']['factor_correct'],[128]*4)
        self.assertEqual(result['arms']['scratch']['factor_correct'],[128]*4)

if __name__=='__main__':unittest.main()
