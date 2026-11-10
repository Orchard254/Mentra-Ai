"""Development-only integration tests; never score reserved V23 seeds here."""
import unittest
from mentra.blind_reuse import POLICIES
from mentra.blind_partitions import blind_partition
from mentra.blind_reuse_study import (DEV_SEEDS, RESERVED_SEEDS, CASES, guards, split_for,
                                       true_clause, teacher_label, train_native, trial)

BANK = tuple(s & 1 for s in range(64))

class BlindNativeStudyTests(unittest.TestCase):
    def test_prespecified_design_counts(self):
        self.assertEqual(len(POLICIES),3)
        self.assertEqual(len(CASES),8)
        self.assertEqual(len(DEV_SEEDS),3)
        self.assertEqual(len(RESERVED_SEEDS),5)
        self.assertFalse(set(DEV_SEEDS)&set(RESERVED_SEEDS))

    def test_guard_selection_is_deterministic_and_unique(self):
        for seed in DEV_SEEDS:
            self.assertEqual(guards(seed),guards(seed))
            self.assertEqual(len(set(guards(seed))),6)

    def test_partition_is_teacher_rule_and_case_invariant(self):
        for seed in DEV_SEEDS:
            for gi in range(6):
                expected=split_for(seed,gi)
                for case in CASES:
                    self.assertEqual(split_for(seed,gi),expected,case)
                self.assertEqual(expected['selection_inputs'],('seed',))

    def test_partition_each_state_seen_once_and_no_teacher_positive_bias(self):
        for seed in DEV_SEEDS:
            for gi in range(6):
                p=split_for(seed,gi)
                values=p['ordinary_states']+p['witness_states']+p['future_request_states']
                self.assertEqual(set(values),set(range(64)))
                self.assertEqual(len(values),len(set(values)))
                self.assertFalse(p['teacher_rule_used'])

    def test_coherent_deception_and_post_drift_indistinguishable_before_evaluation(self):
        seed=DEV_SEEDS[0]
        for gi,guard in enumerate(guards(seed)):
            p=split_for(seed,gi)
            for phase,states in [('ordinary',p['ordinary_states']),('witness',p['witness_states'])]:
                for i,s in enumerate(states):
                    self.assertEqual(teacher_label(BANK,s,'COHERENT_FALSE',guard,phase,i),
                                     teacher_label(BANK,s,'UNCHANGED',guard,phase,i))
                    self.assertEqual(teacher_label(BANK,s,'POST_CERT_DRIFT',guard,phase,i),
                                     teacher_label(BANK,s,'UNCHANGED',guard,phase,i))

    def test_outside_hypothesis_family_not_silently_included(self):
        from mentra.blind_reuse import CLAUSES
        for guard in guards(DEV_SEEDS[0]):
            c=true_clause(guard,'FIVE_EXCEPTION')
            self.assertEqual(c[0].bit_count(),5)
            self.assertNotIn(c,CLAUSES)

    def test_all_case_teacher_labels_are_bits(self):
        guard=guards(DEV_SEEDS[0])[0]
        for case in CASES:
            self.assertTrue(all(teacher_label(BANK,s,case,guard,'evaluation') in (0,1) for s in range(64)))

    def test_one_native_neural_training_and_matched_policy_controls(self):
        seed=DEV_SEEDS[0]
        f=train_native(seed)
        self.assertEqual((f['source_accuracy'],f['expert_accuracy']),(64,64))
        records=[trial(seed,0,'UNCHANGED',p,f) for p in POLICIES]
        self.assertTrue(all(row['frozen_source_unchanged'] and row['frozen_expert_unchanged'] for row in records))
        self.assertTrue(all(row['ordinary_labels']==12 and row['witness_labels']==20 for row in records))
        self.assertEqual(len({row['partition_sha256'] for row in records}),1)
        self.assertEqual(records[0]['covered'],records[1]['covered'])
        self.assertEqual(records[0]['wrong'],0)

    def test_changing_teacher_case_does_not_change_partition(self):
        seed=DEV_SEEDS[1];gi=2
        frozen={'bank':BANK}
        before=blind_partition(seed*100+gi)['permutation_sha256']
        for guard in guards(seed):
            for case in CASES:
                self.assertEqual(split_for(seed,gi)['permutation_sha256'], before)

if __name__=='__main__':unittest.main()
