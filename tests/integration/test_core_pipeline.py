"""End-to-end regression gates for the *maintained* model code, not legacy research."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from mentra.artifacts.checkpoints import load_checkpoint
from mentra.cli import main
from mentra.data.corpus import load_corpus
from mentra.infrastructure.doctor import run_doctor
from mentra.inference.generate import generate
from mentra.modeling.transformer import MentraLM, ModelConfig
from mentra.tokenization.byte import ByteTokenizer
from mentra.training.trainer import TrainOptions, train


def write_datasets(root: Path) -> tuple[Path, Path]:
    a = root / 'train.txt'
    b = root / 'val.txt'
    a.write_text(('cows graze in green fields at morning.\n' * 9) + 'dogs chase bright red balls.\n', encoding='utf-8')
    b.write_text(('birds sing in quiet forests at night.\n' * 8) + 'the river flows beside the road.\n', encoding='utf-8')
    return a, b


class NativeModelTests(unittest.TestCase):
    def test_original_transformer_trains_real_weights(self):
        torch.manual_seed(0)
        m = MentraLM(ModelConfig(context_size=16, n_layers=1, n_heads=4, d_model=16))
        x = torch.randint(0, 256, (2, 16))
        before = m.token_embedding.weight.detach().clone()
        opt = torch.optim.AdamW(m.parameters(), lr=0.01)
        _, loss = m(x, x)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in m.parameters()))
        opt.step()
        self.assertFalse(torch.equal(before, m.token_embedding.weight.detach()))

    def test_utf8_roundtrip(self):
        t = ByteTokenizer()
        self.assertEqual(t.decode(t.encode('Mentra: Nairobi 🧠')), 'Mentra: Nairobi 🧠')

    def test_doctor(self):
        self.assertTrue(run_doctor()['real_gradient_update'])


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.train, self.val = write_datasets(self.root)

    def test_same_file_rejected(self):
        with self.assertRaisesRegex(ValueError, 'paths must be different'):
            load_corpus(self.train, self.train, 16)

    def test_identical_bytes_rejected(self):
        self.val.write_bytes(self.train.read_bytes())
        with self.assertRaisesRegex(ValueError, 'identical'):
            load_corpus(self.train, self.val, 16)

    def test_leaked_line_rejected(self):
        self.val.write_text('birds sing in quiet forests at night.\ncows graze in green fields at morning.\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'leakage'):
            load_corpus(self.train, self.val, 16)

    def test_unsupported_checkpoint_fails_closed(self):
        checkpoint = self.root / 'legacy.pt'
        torch.save({'model': {'weight': torch.ones(3)}}, checkpoint)
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            load_checkpoint(checkpoint)


class TrainAndResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.train, self.val = write_datasets(self.root)
        self.opts = TrainOptions(train_file=self.train, val_file=self.val,
                                 output_dir=self.root / 'run', max_steps=3,
                                 eval_every=1, batch_size=2, learning_rate=0.005,
                                 context_size=16, d_model=16, n_layers=1,
                                 n_heads=4, val_windows=2)

    def test_train_checkpoint_and_inference(self):
        report = train(self.opts)
        self.assertEqual(report['completed_steps'], 3)
        state = load_checkpoint(self.opts.output_dir / 'latest.pt')
        self.assertEqual(state['step'], 3)
        self.assertTrue((self.opts.output_dir / 'best.pt').is_file())
        prediction = generate(str(self.opts.output_dir / 'best.pt'), 'The sun', max_new_tokens=3)
        self.assertTrue(prediction.startswith('The sun'))
        self.assertTrue((self.opts.output_dir / 'report.json').is_file())

    def test_resume_is_exact_same_weights_as_uninterrupted_cpu(self):
        # Save precisely at step 3, reload optimizer + RNG, train to 5.
        initial = train(self.opts)
        before = load_checkpoint(self.opts.output_dir / 'latest.pt')
        self.assertEqual(before['step'], 3)
        resumed = train(replace(self.opts, max_steps=5,
                                resume_from=self.opts.output_dir / 'latest.pt'))
        self.assertEqual(resumed['new_optimizer_steps'], 2)
        self.assertEqual(len(resumed['validation']), 5)
        after = load_checkpoint(self.opts.output_dir / 'latest.pt')
        full_opts = replace(self.opts, output_dir=self.root / 'uninterrupted', max_steps=5)
        train(full_opts)
        control = load_checkpoint(full_opts.output_dir / 'latest.pt')
        self.assertEqual(after['step'], control['step'])
        for key, value in after['model'].items():
            self.assertTrue(torch.equal(value, control['model'][key]), key)

    def test_resume_rejects_modified_data(self):
        train(self.opts)
        self.train.write_text(self.train.read_text() + 'A new line changes provenance.\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'resume rejected'):
            train(replace(self.opts, max_steps=5, resume_from=self.opts.output_dir / 'latest.pt'))

    def test_evaluate_train_set_rejected_as_holdout(self):
        train(self.opts)
        with self.assertRaisesRegex(ValueError, 'refusing to score'):
            main(['evaluate', '--checkpoint', str(self.opts.output_dir / 'best.pt'),
                  '--data-file', str(self.train)])

    def test_cli_doctor(self):
        self.assertEqual(main(['doctor']), 0)


if __name__ == '__main__':
    unittest.main()
