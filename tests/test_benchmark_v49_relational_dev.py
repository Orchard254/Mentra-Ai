"""Guard V49 benchmark's protected seeds and scoring boundaries."""
import inspect
import unittest
from mentra import native_verifier_feedback_v46 as v46
from scripts import benchmark_v49_relational_dev as v49

class V49BenchmarkGuards(unittest.TestCase):
    def test_all_historical_dev_seeds_only(self):
        self.assertEqual(v49.DEV_SEEDS,(64701,64702,64703))
        self.assertFalse(set(v49.DEV_SEEDS)&set(v46.FRESH_SEEDS))

    def test_declared_arms(self):
        self.assertEqual(set(v49.ARMS),{
            'bag_scratch','order_moment_scratch','pairwise_order_scratch',
            'native_order_random','native_order_pretrained',
            'native_bilinear_random','native_bilinear_pretrained'})

    def test_invalid_seeds_fail_before_source_training(self):
        for seed in (64801,64805,0,64701.0,True,64704):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):v49.one(seed)
        for seeds in ([64801],[64701,64701],[64701,64802],[]):
            with self.assertRaises(ValueError):v49.study(seeds)

    def test_invalid_arm_fails_without_training(self):
        with self.assertRaises(ValueError):v49.one(64701,arms=('hidden_oracle',))

    def test_factor_truth_only_in_scoring_function(self):
        src=inspect.getsource(v49.one)
        self.assertNotIn('v46.state(',src)
        self.assertNotIn('target_state(',src)
        self.assertNotIn('v46.HELDOUT_STATES',src)

    def test_strict_new_task_denominator(self):
        self.assertEqual(640*len(v49.DEV_SEEDS),1920)

if __name__=='__main__':unittest.main()
