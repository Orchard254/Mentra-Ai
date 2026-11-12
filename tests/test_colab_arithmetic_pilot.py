"""Sanity and leakage tests for the private-repository Colab pilot."""
import unittest

import torch

from mentra.model import MentraLM, ModelConfig
from scripts.colab_arithmetic_pilot import (
    make_batch, make_example, make_prompt, predict, run, skill_category, split_pairs,
)


class CurriculumTests(unittest.TestCase):
    def test_unordered_pair_splits_do_not_overlap(self):
        for seed in (11, 12, 2026):
            parts = split_pairs(seed)
            self.assertEqual(sum(map(len, parts.values())), 55)
            self.assertEqual(len(set(sum((list(v) for v in parts.values()), []))), 55)
            for name, pairs in parts.items():
                for key, other in parts.items():
                    if name != key:
                        self.assertFalse(set(pairs) & set(other))
                self.assertTrue(any(skill_category(p) == 'carry' for p in pairs))
                self.assertTrue(any(skill_category(p) == 'no_carry' for p in pairs))

    def test_label_loss_only_targets_answer_tokens(self):
        for form in (0, 1):
            ids, labels, n = make_example((7, 9), format_id=form)
            prefix_length = len(make_prompt((7, 9), format_id=form).encode('utf8'))
            self.assertTrue(all(x == -100 for x in labels[:prefix_length - 1]))
            self.assertEqual(bytes(x for x in labels if x >= 0), b'16\n')
            self.assertEqual(n, len(ids) + 1)

    def test_batch_handles_two_digit_labels_and_padding(self):
        cfg = ModelConfig(context_size=64, n_layers=1, n_heads=4, d_model=32)
        x, y, total = make_batch([(7, 8), (0, 3)], cfg, torch.device('cpu'), [0, 1])
        self.assertEqual(x.shape, y.shape)
        self.assertEqual(len(x), 2)
        self.assertGreater(total, 15)
        self.assertTrue(bool((y == -100).any()))
        logits, _ = MentraLM(cfg)(x)
        self.assertEqual(logits.shape[:2], x.shape)

    def test_training_creates_native_checkpoints_without_any_teacher(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            report = run(20261112, steps=2, batch_size=2, eval_every=2, lr=0.003,
                         device='cpu', output_dir=Path(temp), d_model=32, threads=2)
            self.assertEqual(len(report['arms']), 2)
            self.assertEqual(report['arms'][0]['training_presentations'], 4)
            self.assertEqual(report['arms'][1]['training_presentations'], 4)
            self.assertFalse(report['pretrained_weights'])
            for arm in report['arms']:
                artifact = torch.load(arm['checkpoint'], map_location='cpu', weights_only=True)
                self.assertEqual(artifact['tokenizer'], 'utf8-bytes-v1')
                self.assertEqual(artifact['config']['d_model'], 32)
            self.assertTrue((Path(temp) / 'arithmetic_pilot_report.json').is_file())


if __name__ == '__main__':
    unittest.main()
