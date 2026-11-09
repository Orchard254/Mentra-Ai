"""Blind partition properties, without native training or future seeds."""
import unittest
from mentra.blind_partitions import blind_partition
from mentra.blind_reuse import BlindReuse, STATES

BANK = tuple(s & 1 for s in STATES)


class BlindPartitionTests(unittest.TestCase):
    def test_partition_sizes_and_all_states_once(self):
        for seed in (49301, 49302, 49303):
            part = blind_partition(seed)
            self.assertEqual((len(part['ordinary_states']),
                              len(part['witness_states']),
                              len(part['future_request_states'])), (12, 40, 12))
            self.assertEqual(set(part['ordinary_states']+part['witness_states']+
                                 part['future_request_states']), set(STATES))

    def test_no_duplicate_across_sets(self):
        part = blind_partition(49302)
        states = part['ordinary_states']+part['witness_states']+part['future_request_states']
        self.assertEqual(len(set(states)), 64)

    def test_same_seed_reproduces_exact_partition_and_digest(self):
        self.assertEqual(blind_partition(49301), blind_partition(49301))

    def test_distinct_seeds_change_random_permutation(self):
        self.assertNotEqual(blind_partition(49301)['permutation_sha256'],
                            blind_partition(49302)['permutation_sha256'])

    def test_source_has_no_hidden_rule_or_label_parameter(self):
        import inspect
        self.assertEqual(tuple(inspect.signature(blind_partition).parameters), ('seed',))
        part=blind_partition(49301)
        self.assertFalse(part['teacher_rule_used'])
        self.assertFalse(part['teacher_labels_used'])
        self.assertFalse(part['future_request_used_for_witness_selection'])
        self.assertEqual(part['selection_inputs'], ('seed',))

    def test_split_constructor_supports_reuse_without_future_requests(self):
        p=blind_partition(49301)
        ordinary=tuple((state, BANK[state]) for state in p['ordinary_states'])
        guard=BlindReuse(BANK,ordinary,p['witness_states'],policy='blind_active',seed=49301)
        for _ in range(20):
            query=guard.next_query(); guard.observe(query,BANK[query])
        values=[guard.predict(state) for state in p['future_request_states']]
        self.assertEqual(len(values), 12)
        self.assertTrue(all(v in (None,0,1) for v in values))

    def test_seed_bool_negative_and_excess_rejected(self):
        for seed in (True, -1, 2**63, 1.2, '49301', None):
            with self.assertRaisesRegex(ValueError,'INVALID_SPLIT_SEED'):
                blind_partition(seed)

    def test_fixed_seed_not_affectable_by_hidden_teacher_choice(self):
        # Selection has no guard/case arguments. All case assignments use the same split.
        seed=49303
        expected=blind_partition(seed)['permutation_sha256']
        for _hidden_guard in range(0,160,17):
            for _hidden_case in ('UNCHANGED','TRIPLE','FOUR','FIVE','DECEPTION'):
                self.assertEqual(blind_partition(seed)['permutation_sha256'], expected)


if __name__ == '__main__':
    unittest.main()
