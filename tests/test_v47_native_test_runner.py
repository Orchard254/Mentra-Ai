"""Deliberately failed discovery/count/skip/failure controls for native gate."""
from pathlib import Path
import unittest
from scripts.v47_native_test_runner import require_exact_native_tests,require_expected_case_identities,EXPECTED_CASE_IDS


def fake_result(n=9,skips=0,errors=0,failures=0):
    x=unittest.TestResult()
    x.testsRun=n
    x.skipped=[('dummy','skip') for _ in range(skips)]
    x.errors=[('dummy','error') for _ in range(errors)]
    x.failures=[('dummy','failure') for _ in range(failures)]
    return x


class NativeTestCountGuards(unittest.TestCase):
    def test_expected_nine_clean_pass(self):
        self.assertTrue(require_exact_native_tests(fake_result()))

    def test_zero_discovered_must_fail(self):
        with self.assertRaisesRegex(AssertionError,'DISCOVERY_MISMATCH'):
            require_exact_native_tests(fake_result(n=0))

    def test_fewer_than_nine_must_fail(self):
        with self.assertRaisesRegex(AssertionError,'DISCOVERY_MISMATCH'):
            require_exact_native_tests(fake_result(n=8))

    def test_skipped_native_tests_must_fail(self):
        with self.assertRaisesRegex(AssertionError,'TESTS_SKIPPED'):
            require_exact_native_tests(fake_result(skips=1))

    def test_failed_native_test_must_fail(self):
        with self.assertRaisesRegex(AssertionError,'TESTS_FAILED'):
            require_exact_native_tests(fake_result(failures=1))

    def test_native_test_error_must_fail(self):
        with self.assertRaisesRegex(AssertionError,'TESTS_ERRORED'):
            require_exact_native_tests(fake_result(errors=1))

    def test_fabricated_nine_test_suite_rejected_by_identity(self):
        class Dummy(unittest.TestCase):
            def test_wrong_one(self):pass
            def test_wrong_two(self):pass
        suite=unittest.TestSuite([Dummy('test_wrong_one') for _ in range(9)])
        with self.assertRaisesRegex(AssertionError,'TEST_IDENTITIES_MISMATCH'):
            require_expected_case_identities(suite)

    def test_real_local_integration_nine_identities_match_even_when_skipped(self):
        suite=unittest.defaultTestLoader.discover(
            start_dir='tests',pattern='test_native_factor_recovery_integration_v47.py')
        self.assertTrue(require_expected_case_identities(suite))

    def test_workflow_triggers_include_all_locked_native_sources(self):
        yml=(Path(__file__).resolve().parents[1]/'.github/workflows/mentra-v47-exact-dev.yml').read_text()
        for src in ('mentra/model.py','mentra/native_relational_chain.py',
                    'mentra/native_intervention_factors.py',
                    'mentra/native_lora_factors.py',
                    'mentra/native_factor_sidecar.py',
                    'mentra/native_verifier_feedback_v46.py',
                    'mentra/factor_transfer.py',
                    'tests/test_v47_exact_checkout_gate.py',
                    'tests/test_v47_native_test_runner.py',
                    'scripts/v47_native_test_runner.py'):
            with self.subTest(src=src):self.assertIn(src,yml)
        self.assertIn('python -m scripts.v47_native_test_runner',yml)


if __name__=='__main__':unittest.main()
