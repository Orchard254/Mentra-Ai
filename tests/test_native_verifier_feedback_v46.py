import unittest
from collections import Counter

import torch
from torch import nn

from mentra.native_verifier_feedback_v46 import (
    ARMS, DEV_SEEDS, FRESH_SEEDS, HELDOUT_STATES, action_triplets,
    allowed, equivalence_loss, examples, scramble_feedback, state,
    validate_feedback, verifier_pairs,
)


class TinyFactor(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 4)

    def forward(self, x):
        return self.embed(x).mean(1).tanh()


class VerifiedFeedbackV46Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.seed = DEV_SEEDS[0]
        cls.rows = examples(cls.seed, 'train')

    def test_reserved_seed_separation_and_fixed_arms(self):
        self.assertEqual(len(set(DEV_SEEDS + FRESH_SEEDS)), 8)
        self.assertFalse(set(DEV_SEEDS) & set(FRESH_SEEDS))
        self.assertEqual(len(ARMS), 6)

    def test_no_cross_split_noun_pair_leakage(self):
        groups = [{(r.agent, r.patient) for r in examples(self.seed, part)}
                  for part in ('train', 'val', 'test')]
        self.assertTrue(groups[0].isdisjoint(groups[1]))
        self.assertTrue(groups[1].isdisjoint(groups[2]))
        self.assertTrue(groups[0].isdisjoint(groups[2]))
        self.assertEqual([len(examples(self.seed, p)) for p in ('train', 'val', 'test')],
                         [256, 96, 128])

    def test_heldout_factor_states_present_in_test_but_not_allowed(self):
        self.assertEqual(len(HELDOUT_STATES), 4)
        heldout_test = [r for r in examples(self.seed, 'test') if not allowed(r)]
        self.assertGreater(len(heldout_test), 0)
        self.assertTrue(all(state(r) in HELDOUT_STATES for r in heldout_test))
        self.assertGreater(sum(allowed(r) for r in self.rows), 0)

    def test_action_triples_respect_heldout_and_involution(self):
        records = action_triplets(self.seed, self.rows)
        self.assertEqual(len(records), 512)
        self.assertEqual(Counter(r[3] for r in records), {j: 128 for j in range(4)})
        state_by_tokens = {r.tokens(): state(r) for r in self.rows}
        # The after endpoint can be absent from sampled train rows; extract its
        # state from its canonical known grammar tokens without target labels.
        for before, after, twice, action in records:
            self.assertEqual(before, twice)
            self.assertNotEqual(before, after)
            self.assertNotIn((int(before[1] == 3), (before[3] - 24) % 2,
                              int(before[5] == 5), int(before[6] == 7)), HELDOUT_STATES)
            self.assertNotIn((int(after[1] == 3), (after[3] - 24) % 2,
                              int(after[5] == 5), int(after[6] == 7)), HELDOUT_STATES)

    def test_pairwise_teacher_truth_balanced_and_bounded(self):
        pairs = verifier_pairs(self.seed, self.rows)
        self.assertEqual(len(pairs), 512)
        counts = validate_feedback(pairs, self.rows)
        self.assertEqual(set(counts.values()), {64})
        self.assertTrue(all(len(item) == 4 and item[3] in (0, 1) for item in pairs))

    def test_teacher_queries_use_only_existing_train_rows(self):
        rows = {r.tokens() for r in self.rows if allowed(r)}
        for a, b, _, _ in verifier_pairs(self.seed, self.rows):
            self.assertIn(a, rows)
            self.assertIn(b, rows)

    def test_reproducible_pairs(self):
        self.assertEqual(verifier_pairs(self.seed, self.rows),
                         verifier_pairs(self.seed, self.rows))
        self.assertNotEqual(verifier_pairs(DEV_SEEDS[1], examples(DEV_SEEDS[1], 'train')),
                            verifier_pairs(self.seed, self.rows))

    def test_scramble_keeps_factor_balanced_and_corrupts_truth(self):
        raw = verifier_pairs(self.seed, self.rows)
        altered = scramble_feedback(raw, self.seed)
        self.assertEqual([(a, b, j) for a, b, j, _ in raw],
                         [(a, b, j) for a, b, j, _ in altered])
        self.assertEqual(Counter((j, y) for _, _, j, y in raw),
                         Counter((j, y) for _, _, j, y in altered))
        mismatch = sum(a[3] != b[3] for a, b in zip(raw, altered))
        self.assertGreater(mismatch, 128)
        self.assertLess(mismatch, 384)
        with self.assertRaisesRegex(AssertionError, 'INVALID_VERIFIER_TRUTH'):
            validate_feedback(altered, self.rows)

    def test_pairwise_loss_finite_gradient_and_not_constant(self):
        net = TinyFactor()
        pairs = verifier_pairs(self.seed, self.rows)[:12]
        a = torch.tensor([p[0] for p in pairs])
        b = torch.tensor([p[1] for p in pairs])
        factor = torch.tensor([p[2] for p in pairs])
        truth = torch.tensor([p[3] for p in pairs])
        loss = equivalence_loss(net, a, b, factor, truth)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(net.embed.weight.grad)
        self.assertGreater(float(net.embed.weight.grad.abs().sum()), 0)
        opposite = equivalence_loss(net, a, b, factor, 1 - truth)
        self.assertNotEqual(float(loss.detach()), float(opposite.detach()))

    def test_pairwise_loss_rejects_malformed_labels(self):
        net = TinyFactor()
        a = torch.zeros((3, 8), dtype=torch.long)
        factor = torch.zeros(3, dtype=torch.long)
        eq = torch.ones(3, dtype=torch.long)
        with self.assertRaises(ValueError):
            equivalence_loss(net, a, a, torch.full((3,), 4, dtype=torch.long), eq)
        with self.assertRaises(ValueError):
            equivalence_loss(net, a, a, factor, torch.full((3,), 2, dtype=torch.long))
        with self.assertRaises(ValueError):
            equivalence_loss(net, a, a[:2], factor, eq)

    def test_invalid_seed_and_budget_rejected(self):
        with self.assertRaises(ValueError):
            examples(99999, 'train')
        with self.assertRaises(ValueError):
            verifier_pairs(self.seed, self.rows, 15)
        with self.assertRaises(ValueError):
            action_triplets(self.seed, self.rows, 7)


if __name__ == '__main__':
    unittest.main()
