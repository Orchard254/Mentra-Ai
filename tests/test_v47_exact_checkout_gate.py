"""Pure-stdlib checks that exact-repo gate fails closed on bad reproductions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.v47_exact_checkout_gate import run_gate, DEV_SEEDS, ARMS_V46, ARMS_V47


def pretend_v46(seed, arms):
    assert seed in DEV_SEEDS and arms == ARMS_V46
    data = {'source_feedback': (False,0,0),
            'scratch_feedback': (True,640,640)}
    return {'source_qualified':True,'source_test_correct':128,
            'runs':{arm:{'complete_chain':data[arm][0], 'new_correct':data[arm][1],
                         'new_covered':data[arm][2], 'possible_new':640} for arm in arms}}


def pretend_v47(seed, arms):
    assert seed in DEV_SEEDS and arms == ARMS_V47
    return {'source_qualified':True,'source_digest_unchanged':True,
            'source_test_correct':128,'source_validation_correct':96,
            'results': {a:{'complete_chain':True,'new_five_correct':640,
                          'new_five_covered':640,'possible_new':640,
                          'factor_accuracy':{'joint_full_state':True},
                          'factor_training_cost':{'optimizer_steps':50}}
                        for a in arms}}


class ExactGateChecks(unittest.TestCase):
    def test_healthy_matching_result(self):
        with TemporaryDirectory() as d:
            out = run_gate(Path(d), v46_study_seed=pretend_v46,
                           v47_run_development_seed=pretend_v47)
            self.assertTrue(out['matches_historical_v46'])
            self.assertTrue(out['v47_full_recovery'])
            self.assertEqual(sorted(p.name for p in Path(d).glob('exact_*.json')),
                             [f'exact_{s}.json' for s in DEV_SEEDS])
    def test_historical_mismatch_detected(self):
        def broken(*a,**k):
            r=pretend_v46(*a,**k)
            r['runs']['source_feedback']['new_covered']=1
            return r
        with TemporaryDirectory() as d, self.assertRaisesRegex(AssertionError,'EXACT_V46_REPRODUCTION_MISMATCH'):
            run_gate(Path(d),v46_study_seed=broken,v47_run_development_seed=pretend_v47)
    def test_repair_failure_detected(self):
        def broken(*a,**k):
            r=pretend_v47(*a,**k)
            r['results']['pretrained_repaired']['new_five_correct']=639
            return r
        with TemporaryDirectory() as d,self.assertRaisesRegex(AssertionError,'V47_EXACT_REPAIR_NOT_REPLICATED'):
            run_gate(Path(d),v46_study_seed=pretend_v46,v47_run_development_seed=broken)
    def test_protected_or_partial_seeds_refused_before_execution(self):
        def must_not_run(*a,**k):raise AssertionError('BAD_RUN_REACHED')
        for seeds in ((64801,), (64701,), (64701, 64702, 64801), (64701,64701,64703), []):
            with TemporaryDirectory() as d, self.assertRaisesRegex(ValueError,'EXACT_ONLY_THREE'):
                run_gate(Path(d),seeds,v46_study_seed=must_not_run,
                         v47_run_development_seed=must_not_run)

if __name__ == '__main__':
    unittest.main()
