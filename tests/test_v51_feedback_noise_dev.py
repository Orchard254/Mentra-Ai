"""V51 extra fail-closed tests for limits of the parity graph."""
import unittest
from mentra import native_verifier_feedback_v46 as v46
from mentra.discovered_binding_v51 import discover, development_paid_pools, ContradictoryFeedback
from scripts.audit_v51_feedback_noise_dev import study

class NoiseSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t,cls.f,cls.mapping=development_paid_pools(v46.DEV_SEEDS[0])

    def test_bad_self_verification_fails_closed(self):
        f=list(self.f);a=f[0][0];f[0]=(a,a,0,0)
        with self.assertRaises(ContradictoryFeedback):discover(self.t,f,require_full_budget=False)

    def test_false_bridge_may_be_undetectable(self):
        # Explicit counterexample to any claim that ALL erroneous feedback is detected.
        f=list(self.f);a,b,j,e=f[0];f[0]=(a,b,j,1-e)
        d=discover(self.t,f,require_full_budget=False)
        self.assertIsNotNone(d)

    def test_protected_seed_denied_for_noise_sweep(self):
        for s in (64801,64802,64704):
            with self.assertRaises(ValueError):study([s])

    def test_noise_audit_counts_exact_queries(self):
        r=study([v46.DEV_SEEDS[0]])
        self.assertEqual(r['records'][0]['one_bit_flips_tested'],64)
        self.assertEqual(sum(r['aggregate'].values()),64)
        self.assertGreater(r['aggregate'].get('undetected_but_recovery_unchanged',0),0)
        self.assertGreater(r['aggregate'].get('refused_after_corruption',0),0)

if __name__=='__main__':unittest.main()
