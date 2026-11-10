"""V24 study design tests only on developmental inputs / seeds."""
import inspect
import unittest
from mentra.rule_patch_fresh import DEV_SEEDS, FRESH_SEEDS, POLICIES, CASES, split, selected_guards, train_native, trial
from mentra.blind_reuse import CLAUSES

class NativeRulePatchStudyTests(unittest.TestCase):
    def test_fresh_and_dev_seeds_disjoint(self):
        self.assertFalse(set(DEV_SEEDS)&set(FRESH_SEEDS))
        self.assertEqual((len(DEV_SEEDS),len(FRESH_SEEDS),len(POLICIES),len(CASES)),(3,5,4,8))

    def test_partitions_unchanged_by_teacher_case_or_guard(self):
        for seed in DEV_SEEDS:
            for gi in range(6):
                a=split(seed,gi)
                self.assertEqual(a['selection_inputs'],('seed',))
                self.assertFalse(a['teacher_labels_used'])
                for case in CASES:
                    self.assertEqual(split(seed,gi)['permutation_sha256'],a['permutation_sha256'])

    def test_guard_count_and_partition_uniqueness(self):
        for seed in DEV_SEEDS:
            self.assertEqual(len(set(selected_guards(seed))),6)
            for gi in range(6):
                p=split(seed,gi)
                vals=p['ordinary_states']+p['witness_states']+p['future_request_states']
                self.assertEqual(len(set(vals)),64)

    def test_split_interface_no_teacher_rule_input(self):
        self.assertEqual(tuple(inspect.signature(split).parameters),('seed','replicate'))

    def test_real_native_dev_frozen_and_control_budget(self):
        seed=DEV_SEEDS[0]; frozen=train_native(seed)
        self.assertEqual((frozen['source_accuracy'],frozen['expert_accuracy']),(64,64))
        r=[trial(seed,0,'TRIPLE_EXCEPTION',policy,frozen) for policy in POLICIES]
        self.assertTrue(all(x['neural_fingerprints_unchanged'] for x in r))
        self.assertEqual(len({x['partition_sha256'] for x in r}),1)
        self.assertTrue(all((x['ordinary_labels'],x['witness_labels'])==(12,20) for x in r))
        self.assertEqual(r[3]['actionable_revision'],0)

    def test_five_feature_missing_from_proposed_grammar(self):
        self.assertTrue(all(clause[0].bit_count() in (3,4) for clause in CLAUSES))

if __name__=='__main__':unittest.main()
