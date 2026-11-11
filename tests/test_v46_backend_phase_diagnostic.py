"""Fail-closed zero-compute contract tests for the source-phase numeric audit."""
import unittest
import tempfile
from pathlib import Path
from scripts.diagnose_v46_mkldnn_phases import ALLOWED_SEEDS, summarize, validate_seed, verify_locked_sources, LOCKED_BLOBS


def fixture():
    result = []
    for source in (True, False):
        for factor in (True, False):
            for evaluation in (True, False):
                result.append({
                    'source_mkldnn': source,
                    'factor_mkldnn': factor,
                    'eval_mkldnn': evaluation,
                    'new_correct': 264 if source else 128,
                    'new_covered': 384 if source else 128,
                    'source_native_sha256': 'source_on' if source else 'source_off',
                })
    return result


class TestV46BackendDiagnostic(unittest.TestCase):
    def test_source_lock_matches_active_native_modules(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(verify_locked_sources(root), LOCKED_BLOBS)

    def test_source_lock_rejects_injected_blob_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relative in LOCKED_BLOBS:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'forged source')
            with self.assertRaisesRegex(AssertionError, 'V46_SOURCE_GIT_BLOB_MISMATCH'):
                verify_locked_sources(root)

    def test_only_inspected_dev_seed_allowed(self):
        self.assertEqual(ALLOWED_SEEDS, (64703,))
        validate_seed(64703)
        for seed in (64701, 64702, 64801, 64802, 64803, 64804, 64805,
                     0, 64703.0, True, None, '64703'):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                validate_seed(seed)

    def test_detects_source_phase_only_change(self):
        z = summarize(fixture())
        self.assertTrue(z['phase_isolation_observed'])
        self.assertTrue(z['source_training_hash_differs'])
        self.assertEqual(z['source_on_scores'], [[264, 384]])
        self.assertEqual(z['source_off_scores'], [[128, 128]])
        self.assertFalse(z['factor_phase_changes_scores_within_source_state'])
        self.assertFalse(z['evaluation_phase_changes_scores_within_source_state'])

    def test_detects_factor_phase_effect_injected(self):
        data = fixture()
        data[0]['new_correct'] = 10
        z = summarize(data)
        self.assertFalse(z['phase_isolation_observed'])
        self.assertTrue(z['factor_phase_changes_scores_within_source_state'])

    def test_detects_eval_phase_effect_injected(self):
        data = fixture()
        data[0]['new_correct'] = 10
        z = summarize(data)
        self.assertTrue(z['evaluation_phase_changes_scores_within_source_state'])

    def test_rejects_incomplete_and_duplicate_phase_matrix(self):
        data = fixture()
        with self.assertRaises(ValueError):
            summarize(data[:-1])
        data[0] = dict(data[1])
        with self.assertRaises(ValueError):
            summarize(data)


if __name__ == '__main__':
    unittest.main()
