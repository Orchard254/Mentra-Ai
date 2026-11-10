import unittest
import torch
from scripts.diagnose_native_v46 import diagnose_seed,pool_accounting
from mentra import native_lora_factors as lora
from mentra import native_verifier_feedback_v46 as v46

class DiagnosticTests(unittest.TestCase):
    def test_rejects_non_development_seed_before_training(self):
        with self.assertRaises(ValueError):diagnose_seed(-1)
        with self.assertRaises(ValueError):diagnose_seed(True)

    def test_duplicate_accounting(self):
        a=tuple([((1,),(2,),(1,),0)]*512)
        b=tuple([((1,1,1,24),(1,1,1,26),1,1)]*512)
        r=pool_accounting(a,b,64701,1)
        self.assertEqual(r['action_records'],512)
        self.assertEqual(r['distinct_action_requests'],1)
        self.assertEqual(r['distinct_feedback_requests_visited'],1)
        self.assertLessEqual(r['visited_record_indices'],64)

    def test_verifier_crosses_verb_families(self):
        for seed in v46.DEV_SEEDS:
            rows=v46.examples(seed,'train')
            r=pool_accounting(v46.action_triplets(seed,rows),v46.verifier_pairs(seed,rows),seed,1)
            self.assertGreater(r['verb_feedback_cross_family_records'],0)

    def test_observation_does_not_change_training(self):
        torch.set_num_threads(2)
        seed=v46.DEV_SEEDS[0]
        original=lora.NativeAttentionLoRAFactors
        observed=diagnose_seed(seed,2,2)
        self.assertIs(original,lora.NativeAttentionLoRAFactors)
        baseline=v46.study_seed(seed,2,2)
        for arm in v46.ARMS:
            x,y=observed['runs'][arm],baseline['runs'][arm]
            for field in ('stages','factor_accuracy_audit','new_correct','new_covered','heldout_factor_recovery_up_to_sign'):
                self.assertEqual(x[field],y[field])
            counts=x['audited_pool_accounting']
            self.assertLessEqual(counts['visited_record_indices'],128)
            if arm.endswith('action_only'):self.assertEqual(counts['distinct_feedback_requests_used'],0)

if __name__=='__main__':unittest.main()
