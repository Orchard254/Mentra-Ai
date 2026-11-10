"""Pure-math tests for the additive, development-only V46 checkpoint diagnostic."""
import unittest
import torch
from scripts.diagnose_native_v46_checkpoints import ridge_readability


class CheckpointProbeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(146)
        self.train_y=torch.randint(0,2,(160,4))
        self.test_y=torch.randint(0,2,(48,4))
        self.train_x=(self.train_y.float()*2-1)+.01*torch.randn(160,4)
        self.test_x=(self.test_y.float()*2-1)+.01*torch.randn(48,4)
        self.heldout=torch.tensor([True]*12+[False]*36)

    def test_perfectly_readable_factors(self):
        r=ridge_readability(self.train_x,self.train_y,self.test_x,self.test_y,self.heldout)
        self.assertEqual(r['test_correct_by_factor'],[48]*4)
        self.assertEqual(r['heldout_correct_by_factor'],[12]*4)
        self.assertEqual(r['train_total'],160)

    def test_probe_fit_ignores_test_labels(self):
        r=ridge_readability(self.train_x,self.train_y,self.test_x,self.test_y,self.heldout)
        changed=ridge_readability(self.train_x,self.train_y,self.test_x,1-self.test_y,self.heldout)
        self.assertEqual(r['test_correct_by_factor'],[48]*4)
        self.assertEqual(changed['test_correct_by_factor'],[0]*4)

    def test_rejects_bad_shapes_and_strength(self):
        with self.assertRaisesRegex(ValueError,'INVALID_PROBE_TARGETS'):
            ridge_readability(self.train_x,self.train_y[:5],self.test_x,self.test_y,self.heldout)
        with self.assertRaisesRegex(ValueError,'INVALID_HELDOUT_MASK'):
            ridge_readability(self.train_x,self.train_y,self.test_x,self.test_y,self.heldout.float())
        with self.assertRaisesRegex(ValueError,'INVALID_RIDGE_STRENGTH'):
            ridge_readability(self.train_x,self.train_y,self.test_x,self.test_y,self.heldout,0)


if __name__=='__main__':
    unittest.main()
