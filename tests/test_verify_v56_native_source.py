import sys,tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from unittest.mock import patch
from verify_v56_native_source import LOCKED, git_blob_hash, verify

class GitBlobGate(unittest.TestCase):
    def test_canonical_empty_git_blob(self):
        self.assertEqual(git_blob_hash(b''),'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391')
    def test_missing_original_dependency_fails(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(AssertionError,'MISSING_EXACT'):
                verify(d)
    def test_replaced_original_dependency_fails(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'mentra/model.py';target.parent.mkdir(parents=True)
            target.write_bytes(b'def modified(): return None\n')
            with patch('verify_v56_native_source.LOCKED',{'mentra/model.py':LOCKED['mentra/model.py']}):
                with self.assertRaisesRegex(AssertionError,'NATIVE_BLOB_MISMATCH'):
                    verify(d)
    def test_perfect_minimal_lock_passes(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'locked.txt';target.write_bytes(b'expected\n')
            with patch('verify_v56_native_source.LOCKED',{'locked.txt':git_blob_hash(b'expected\n')}):
                self.assertEqual(verify(d)['count'],1)
    def test_no_empty_native_lock(self):
        self.assertGreaterEqual(len(LOCKED),10)
if __name__=='__main__':unittest.main()
