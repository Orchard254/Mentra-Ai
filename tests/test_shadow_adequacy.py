"""V25 development only; no reserved fresh seeds are used in tests."""
import unittest
from mentra.blind_reuse import CLAUSES, STATES
from mentra.blind_partitions import blind_partition
from mentra.rule_patch import OnlineRulePatch
from mentra.shadow_adequacy import (
    ShadowAdequacyPatch, ShadowBackoffPatch, SHADOW_COUNT, SHADOW_MASKS,
)
from mentra.shadow_adequacy_study import (
    CASES, DEV_SEEDS, FRESH_SEEDS, split, guards, train_native, trial,
    POLICIES,
)

BANK = tuple((s >> 1) & 1 for s in STATES)
PART = blind_partition(53501 * 100)


def make(cls, policy='patch_active', case='UNCHANGED', guard=0):
    from mentra.blind_reuse_study import teacher_label
    ordinary = tuple((s, teacher_label(BANK, s, case, guard, 'ordinary'))
                     for s in PART['ordinary_states'])
    return cls(BANK, ordinary, PART['witness_states'], policy=policy, seed=10)


def complete(gate, case='UNCHANGED', guard=0):
    from mentra.blind_reuse_study import teacher_label
    for i in range(20):
        q = gate.next_query()
        gate.observe(q, teacher_label(BANK, q, case, guard, 'witness', i))
    return gate


class ShadowAdequacyTests(unittest.TestCase):
    def test_shadow_bank_contains_all_six_bit_rule_types(self):
        self.assertGreater(SHADOW_COUNT, 401)
        self.assertEqual(len(SHADOW_MASKS), len(set(SHADOW_MASKS)))
        self.assertIn(0, SHADOW_MASKS)
        self.assertEqual(sum(c[0].bit_count() == 3 for c in CLAUSES), 160)
        five = sum(1 << s for s in STATES if s & 31 == 31)
        self.assertIn(five, SHADOW_MASKS)

    def test_no_future_request_preview_or_extra_teacher_labels(self):
        a = complete(make(ShadowBackoffPatch))
        self.assertEqual(a.report()['future_request_input_preview'], 0)
        self.assertEqual(a.report()['extra_teacher_labels'], 0)
        self.assertEqual(a.report()['retained_labeled_rows'], 0)

    def test_query_sequence_identical_for_active_baseline(self):
        a = make(OnlineRulePatch)
        b = make(ShadowBackoffPatch)
        for i in range(20):
            q = a.next_query()
            self.assertEqual(q, b.next_query())
            a.observe(q, BANK[q]); b.observe(q, BANK[q])
        self.assertEqual(a.survivors, b.survivors)
        for s in PART['future_request_states']:
            self.assertEqual(a.predict(s), b.predict(s))

    def test_query_sequence_identical_for_fixed_baseline(self):
        a = make(OnlineRulePatch, 'patch_fixed')
        b = make(ShadowBackoffPatch, 'patch_fixed')
        for i in range(20):
            q = a.next_query()
            self.assertEqual(q, b.next_query())
            a.observe(q, BANK[q]); b.observe(q, BANK[q])

    def test_single_dishonest_witness_not_mistaken_for_new_family(self):
        gate = make(ShadowBackoffPatch)
        for i in range(20):
            q = gate.next_query()
            gate.observe(q, BANK[q] ^ int(i == 0))
        self.assertEqual(gate.confirmed_disagreements, 1)
        self.assertFalse(gate.report()['structural_gap_supported'])
        self.assertTrue(all(gate.predict(s) is None for s in PART['future_request_states']))

    def test_external_invalidation_blocks_composed_predictions(self):
        g = complete(make(ShadowBackoffPatch))
        g.invalidate()
        self.assertTrue(all(g.predict(s) is None for s in PART['future_request_states']))

    def test_strict_shadow_cannot_add_predictions_to_baseline(self):
        original = complete(make(OnlineRulePatch))
        guarded = complete(make(ShadowAdequacyPatch))
        for s in PART['future_request_states']:
            if guarded.predict(s) is not None:
                self.assertEqual(guarded.predict(s), original.predict(s))

    def test_backoff_cannot_change_any_legacy_answer(self):
        for case in ('UNCHANGED', 'TRIPLE_EXCEPTION', 'FIVE_EXCEPTION'):
            guard = 7
            a = complete(make(OnlineRulePatch, case=case, guard=guard), case, guard)
            b = complete(make(ShadowBackoffPatch, case=case, guard=guard), case, guard)
            for s in PART['future_request_states']:
                if a.predict(s) is not None:
                    self.assertEqual(a.predict(s), b.predict(s))

    def test_two_clause_union_recovered_without_retraining_source(self):
        from mentra.blind_reuse_study import teacher_label
        guard = 2
        gate = complete(make(ShadowBackoffPatch, case='TWO_TRIPLE_EXCEPTIONS', guard=guard),
                        'TWO_TRIPLE_EXCEPTIONS', guard)
        self.assertTrue(gate.report()['structural_gap_supported'])
        observed = []
        for s in PART['future_request_states']:
            p = gate.predict(s)
            if p is not None:
                observed.append(p)
                self.assertEqual(p, teacher_label(BANK, s, 'TWO_TRIPLE_EXCEPTIONS', guard, 'evaluation'))
        self.assertTrue(observed)

    def test_no_reserved_seed_in_development_test(self):
        self.assertFalse(set(DEV_SEEDS) & set(FRESH_SEEDS))
        self.assertEqual((len(DEV_SEEDS), len(FRESH_SEEDS), len(POLICIES), len(CASES)), (3, 5, 4, 8))

    def test_partition_teacher_independent(self):
        for seed in DEV_SEEDS:
            for replica in range(6):
                p = split(seed, replica)
                self.assertEqual(p['selection_inputs'], ('seed',))
                self.assertFalse(p['teacher_rule_used'])
                self.assertEqual(len(set(p['ordinary_states'] + p['witness_states'] +
                                         p['future_request_states'])), 64)
                for _case in CASES:
                    self.assertEqual(split(seed, replica), p)

    def test_dev_native_training_and_matched_arm_budget(self):
        seed = DEV_SEEDS[0]
        frozen = train_native(seed)
        self.assertEqual((frozen['source_accuracy'], frozen['expert_accuracy']), (64, 64))
        reports = [trial(seed, 0, 'TWO_TRIPLE_EXCEPTIONS', policy, frozen)
                   for policy in POLICIES]
        self.assertTrue(all(row['old_weights_unchanged'] for row in reports))
        self.assertEqual(len({row['partition_sha256'] for row in reports}), 1)
        self.assertTrue(all((row['ordinary_labels'], row['witness_labels']) == (12, 20)
                            for row in reports))
        self.assertEqual(reports[0]['query_sequence'], reports[2]['query_sequence'])


if __name__ == '__main__':
    unittest.main()
