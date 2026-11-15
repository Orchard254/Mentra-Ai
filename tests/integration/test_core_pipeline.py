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


class ReadinessLearningTests(unittest.TestCase):
    """The native student must learn one mapping, and failure must stay visible."""

    def setUp(self):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        self.addCleanup(torch.use_deterministic_algorithms, False)

    def _verdict(self, run, lesson):
        from mentra.evaluation.operations import score_operations
        from mentra.evaluation.readiness import constant_label_accuracy, readiness_verdict
        return score_operations, readiness_verdict(
            training=run.training,
            teaching=score_operations(run.model, run.taught),
            teaching_oracle=score_operations(run.model, run.taught),
            exam=score_operations(run.model, lesson.exam),
            baseline_accuracy=constant_label_accuracy(lesson.exam))

    def test_native_student_learns_a_small_input_dependent_mapping(self):
        from mentra.data.readiness import make_readiness_lesson
        from mentra.evaluation.operations import score_operations
        from mentra.training.readiness import ReadinessOptions, train_readiness
        lesson = make_readiness_lesson()
        # The evidenced configuration of research/learning-readiness (400 steps).
        run = train_readiness(lesson, ReadinessOptions(seed=42, max_steps=400, batch_size=32,
                                                       check_interval=50))
        exam = score_operations(run.model, lesson.exam)
        _, verdict = self._verdict(run, lesson)
        self.assertEqual(verdict['state'], 'learned_mapping')
        self.assertGreaterEqual(exam['accuracy'], .95)
        self.assertEqual(exam['termination_rate'], 1.0)
        self.assertEqual(run.training['optimizer_steps_applied'], 400)
        self.assertGreater(run.training['changed_parameter_tensors'], 0)
        self.assertLess(run.training['final_answer_loss'],
                        run.training['first_answer_loss'] - 1.0)

    def test_injected_training_failure_is_reported_as_failure(self):
        from mentra.data.readiness import make_readiness_lesson
        from mentra.training.readiness import ReadinessOptions, train_readiness
        lesson = make_readiness_lesson()
        run = train_readiness(lesson, ReadinessOptions(seed=42, max_steps=50, batch_size=32,
                                                       check_interval=50, mode='no_update'))
        _, verdict = self._verdict(run, lesson)
        self.assertEqual(verdict['state'], 'failed_training')
        self.assertIn('no_parameter_change', verdict['reasons'])
        self.assertEqual(run.training['optimizer_steps_applied'], 0)
        self.assertEqual(run.training['loop_iterations'], 50)

    def test_readiness_runner_orchestrates_every_arm_and_records_evidence(self):
        import importlib.util
        from pathlib import Path
        runner_path = (Path(__file__).resolve().parents[2] / 'research' / 'learning-readiness'
                       / 'run.py')
        spec = importlib.util.spec_from_file_location('readiness_runner', runner_path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        import tempfile
        with tempfile.TemporaryDirectory() as name:
            report = runner.run(Path(name) / 'run', max_steps=2)
            self.assertEqual(report['status'], 'complete')
            self.assertEqual(len(report['results']), 5)
            allowed = {'learned_mapping', 'memorized_only', 'failed_training'}
            self.assertTrue(set(report['states'].values()) <= allowed)
            for record in report['results']:
                self.assertIn('reasons', record['verdict'])
                self.assertIn('checks', record['verdict'])
                self.assertTrue((Path(name) / 'run' / f"{record['arm']}-candidate.pt").is_file())
                self.assertTrue((Path(name) / 'run' / 'results.json').is_file())
            # A run that never trained can never be reported as a failure-free success.
            self.assertEqual(report['states']['untrained'], 'failed_training')
            self.assertEqual(report['states']['no_update'], 'failed_training')
            self.assertEqual(report['results'][0]['training']['optimizer_steps_applied'], 2)
            self.assertEqual(report['results'][1]['training']['optimizer_steps_applied'], 0)


class FailureDiagnosisInstrumentTests(unittest.TestCase):
    """The diagnosis instrument must not leak or mislabel its own examination."""

    def test_fresh_hard_category_set_is_disjoint_and_correctly_labelled(self):
        import importlib.util
        import json
        from pathlib import Path
        from mentra.data.foundations import scaffold_answer
        script = (Path(__file__).resolve().parents[2] / 'research' / 'failure-diagnosis'
                  / 'hard_category_scale.py')
        spec = importlib.util.spec_from_file_location('hard_category_scale', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # The research script is frozen; bind its historical DATA location to
        # the same fixtures relocated when the top-level datasets/ was retired.
        module.DATA = Path(__file__).resolve().parents[2] / 'tests/fixtures/legacy/academy/remediation'
        categories = module.build_set()
        committed = module.committed_prompts()
        for name, rows in categories.items():
            prompts = {row.prompt for row in rows}
            self.assertEqual(len(prompts), len(rows), name)
            self.assertFalse(prompts & committed, f'{name} leaks committed prompts')
            for row in rows:
                self.assertEqual(scaffold_answer(row.prompt), row.answer, row.prompt)
        # The committed evidence file must be the set this generator produces.
        committed_set = Path(__file__).resolve().parents[2] / 'research' / 'failure-diagnosis' \
            / 'hard-category-set.jsonl'
        expected = [{'category': name, 'prompt': row.prompt, 'answer': row.answer}
                    for name, rows in categories.items() for row in rows]
        actual = [json.loads(line) for line
                  in committed_set.read_text(encoding='utf-8').splitlines() if line.strip()]
        self.assertEqual(actual, expected)

    def test_failure_classifier_reports_the_measured_cause(self):
        from mentra.evaluation.diagnosis import classify_failure
        good = {'accuracy': 1.0, 'qualifies': True, 'failing_metrics': {}}
        hard = {'accuracy': .94, 'qualifies': False, 'failing_metrics': {'cohort:3:last': .9375}}
        memorised = classify_failure(training_worked=True, taught=good, held_out=hard,
                                     accepted_skills=[])
        self.assertEqual(memorised['state'], 'memorized_without_generalization')
        forgotten = classify_failure(training_worked=True, taught=good, held_out=good,
                                     accepted_skills=['same'],
                                     retention_drops=({'skill': 'same', 'before': .99,
                                                       'after': .83, 'established': True},))
        self.assertEqual(forgotten['state'], 'forgetting')
        failed = classify_failure(training_worked=False, taught=good, held_out=good,
                                  accepted_skills=[])
        self.assertEqual(failed['state'], 'failed_training')
        # Issue #77: without a declared inventory the attempt is never a pass.
        undeclared = classify_failure(training_worked=True, taught=good, held_out=good)
        self.assertNotEqual(undeclared['state'], 'passed')
        self.assertEqual(undeclared['state'], 'retention_not_measured')

    def test_instrument_recomputes_the_answer_key_and_forwards_termination(self):
        """Issue #77: the retrospective readiness check uses measured facts."""
        import importlib.util
        from pathlib import Path
        from mentra.data.foundations import Row
        script = (Path(__file__).resolve().parents[2] / 'research' / 'failure-diagnosis'
                  / 'instrument_checkpoints.py')
        spec = importlib.util.spec_from_file_location('instrument_checkpoints', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # The oracle is recomputed from the prompt, never read from the key.
        self.assertEqual(module.independent_answer('SAME EKH EKH='), '1')
        self.assertEqual(module.independent_answer('SAME EKH OKH='), '0')
        self.assertEqual(module.independent_answer('POS1 FDB FDE='), '1')
        self.assertEqual(module.independent_answer('ALL 0 1 0='), '0')
        self.assertEqual(module.independent_answer('COPY AB='), 'AB')
        self.assertIsNone(module.independent_answer('MYSTERY 1='))
        # A stored key that disagrees with the recomputed one is reported.
        rows = (Row('SAME EKH EKH=', '1'), Row('SAME EKH OKH=', '1'))
        verified, mismatches, unverified = module.oracle_rows(rows)
        self.assertEqual(len(verified), 2)
        self.assertEqual(len(mismatches), 1)
        self.assertEqual(mismatches[0]['recomputed'], '0')
        self.assertEqual(unverified, 0)
        # A prompt the verifiers cannot handle is unverified, never guessed.
        unknown, no_mismatch, unverified = module.oracle_rows((Row('MYSTERY 1=', '7'),))
        self.assertEqual(unknown, ())
        self.assertEqual(no_mismatch, [])
        self.assertEqual(unverified, 1)

    def test_instrument_evidence_records_real_termination_and_verified_oracles(self):
        """The committed instrument evidence must contain measured, not assumed, facts."""
        import json
        from pathlib import Path
        evidence = Path(__file__).resolve().parents[2] / 'research' / 'failure-diagnosis' \
            / 'instrument.json'
        report = json.loads(evidence.read_text(encoding='utf-8'))
        self.assertTrue(report['results'])
        for record in report['results']:
            self.assertIn('terminated', record['taught'])
            self.assertIn('terminated', record['held_out'])
            self.assertEqual(record['taught']['terminated'], record['taught']['total'])
            self.assertEqual(record['held_out']['terminated'], record['held_out']['total'])
            self.assertTrue(record['taught_oracle']['independently_verified'])
            self.assertEqual(record['taught_oracle']['key_mismatches'], [])
            self.assertEqual(record['taught_oracle']['unverified_rows'], 0)
            # No archived checkpoint was ever promoted.
            self.assertFalse(record['officially_accepted'])
            verdict = record['diagnosis']
            self.assertIn(verdict['state'], {'passed', 'forgetting',
                                             'memorized_without_generalization',
                                             'retention_not_measured', 'failed_training',
                                             'teaching_not_reproduced'})
            if verdict['accepted_skill_inventory']['skills'] is not None:
                names = verdict['accepted_skill_inventory']['skills']
                recorded = sorted(row['skill'] for row in verdict['retention_rows'])
                self.assertEqual(names, recorded)
            readiness = record.get('readiness_verdict')
            if readiness is not None:
                # The archived runs have no loss history, so no verdict may be
                # reported as fully verified.
                self.assertFalse(readiness['fully_verified'])


if __name__ == '__main__':
    unittest.main()
