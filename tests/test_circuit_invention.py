"""V26 scoped tests on development seeds only; never run fresh reserved here."""
import unittest
from mentra.circuit_invention import (
    MAX_GATES, OPS, enumerate_circuits, truth_table, CircuitInventionPatch,
)
from mentra.shadow_adequacy import SHADOW_MASKS, ShadowBackoffPatch
from mentra.circuit_invention_study import (
    DEV_SEEDS, FRESH_SEEDS, POLICIES, CASES, split, hidden_choices,
    label, train_native, trial,
)
from mentra.blind_reuse import STATES

BANK = tuple((s >> 1) & 1 for s in STATES)
SEED, REPLICATE = DEV_SEEDS[0], 0
PART = split(SEED, REPLICATE)


def make(cls, case='PARITY3', policy='patch_fixed'):
    ordinary = tuple((s, label(BANK,s,case,seed=SEED,replicate=REPLICATE,phase='ordinary'))
                     for s in PART['ordinary_states'])
    return cls(BANK,ordinary,PART['witness_states'],policy=policy,seed=109)


def finish(model, case='PARITY3'):
    for index in range(20):
        state = model.next_query()
        model.observe(state,label(BANK,state,case,seed=SEED,replicate=REPLICATE,
                                  phase='witness',query_index=index))
    return model


class CircuitInventionTests(unittest.TestCase):
    def test_generated_family_sizes_and_primitives(self):
        levels=enumerate_circuits()
        self.assertEqual(MAX_GATES,3)
        self.assertEqual(OPS,('&','|','^'))
        self.assertEqual(tuple(map(len,levels)),(14,150,2280,33910))
        self.assertEqual(len(set(t for level in levels for t,_ in level)),36354)

    def test_new_parity3_not_in_v25_shadow_templates(self):
        bits,_=hidden_choices(SEED,REPLICATE)
        delta=truth_table(lambda s: ((s>>bits[0])&1)^((s>>bits[1])&1)^((s>>bits[2])&1))
        self.assertNotIn(delta,SHADOW_MASKS)
        self.assertTrue(any(delta==t for t,_ in enumerate_circuits()[2]))

    def test_new_parity4_not_in_v25_shadow_templates(self):
        bits,_=hidden_choices(SEED,REPLICATE)
        delta=truth_table(lambda s: ((s>>bits[0])&1)^((s>>bits[1])&1)^((s>>bits[2])&1)^((s>>bits[3])&1))
        self.assertNotIn(delta,SHADOW_MASKS)
        self.assertTrue(any(delta==t for t,_ in enumerate_circuits()[3]))

    def test_fresh_seed_list_is_sealed_from_development(self):
        self.assertFalse(set(DEV_SEEDS)&set(FRESH_SEEDS))
        self.assertEqual(len(DEV_SEEDS),3)
        self.assertEqual(len(FRESH_SEEDS),5)

    def test_independent_seed_only_split(self):
        for seed in DEV_SEEDS:
            for repl in range(6):
                part=split(seed,repl)
                self.assertEqual(part['selection_inputs'],('seed',))
                self.assertFalse(part['teacher_rule_used'])
                self.assertFalse(part['future_request_used_for_witness_selection'])
                self.assertEqual(len(set(part['ordinary_states']+part['witness_states']+
                                         part['future_request_states'])),64)
                for case in CASES:
                    self.assertEqual(split(seed,repl)['permutation_sha256'],part['permutation_sha256'])

    def test_labels_hidden_in_study_code_not_candidate_generation(self):
        first=enumerate_circuits()
        for case in CASES:
            _=label(BANK,3,case,seed=SEED,replicate=REPLICATE,phase='ordinary')
        self.assertIs(enumerate_circuits(),first)

    def test_invented_parity_program_on_heldout_without_data_leak(self):
        model=finish(make(CircuitInventionPatch),'PARITY3')
        r=model.report()
        self.assertEqual(r['induction_status'],'MIN_COST_PROGRAMS')
        self.assertEqual(r['induced_gate_cost'],2)
        self.assertEqual(r['min_cost_consistent_program_count'],1)
        self.assertEqual(r['new_teacher_labels_for_invention'],0)
        for s in PART['future_request_states']:
            self.assertEqual(model.predict(s),label(BANK,s,'PARITY3',seed=SEED,
                                replicate=REPLICATE,phase='evaluation'))

    def test_v25_accepted_answers_are_preserved(self):
        for case in ('UNCHANGED','TRIPLE_EXCEPTION','XOR_PAIR_AND'):
            v25=finish(make(ShadowBackoffPatch,case),case)
            v26=finish(make(CircuitInventionPatch,case),case)
            for s in PART['future_request_states']:
                if v25.predict(s) is not None:
                    self.assertEqual(v26.predict(s),v25.predict(s))

    def test_fixed_query_path_identical_to_v25(self):
        prior=make(ShadowBackoffPatch, 'PARITY4')
        synth=make(CircuitInventionPatch,'PARITY4')
        for i in range(20):
            state=prior.next_query()
            self.assertEqual(synth.next_query(),state)
            target=label(BANK,state,'PARITY4',seed=SEED,replicate=REPLICATE,
                         phase='witness',query_index=i)
            prior.observe(state,target)
            synth.observe(state,target)
        self.assertEqual(prior.used_mask,synth.used_mask)

    def test_out_of_scope_random_and_parity5_refuse(self):
        for case in ('HASHED_RANDOM','PARITY5'):
            model=finish(make(CircuitInventionPatch,case),case)
            self.assertNotEqual(model.report()['induction_status'],'MIN_COST_PROGRAMS')
            self.assertTrue(all(model.predict(s) is None for s in PART['future_request_states']))

    def test_single_corrupted_witness_cannot_create_new_program(self):
        model=finish(make(CircuitInventionPatch,'ONE_FALSE_WITNESS'),'ONE_FALSE_WITNESS')
        self.assertEqual(model.confirmed_disagreements,1)
        self.assertTrue(all(model.predict(s) is None for s in PART['future_request_states']))

    def test_external_invalidation_blocks_invented_answers(self):
        model=finish(make(CircuitInventionPatch),'PARITY3')
        model.invalidate()
        self.assertTrue(all(model.predict(s) is None for s in PART['future_request_states']))

    def test_no_wrong_when_unseen_state_is_training_state(self):
        model=finish(make(CircuitInventionPatch),'PARITY3')
        with self.assertRaisesRegex(ValueError,'OBSERVED_INPUT_NOT_HELDOUT'):
            model.predict(PART['ordinary_states'][0])

    def test_real_native_matched_four_arm_budget(self):
        source=train_native(SEED)
        self.assertEqual((source['source_accuracy'],source['expert_accuracy']),(64,64))
        records=[trial(SEED,REPLICATE,'PARITY3',arm,source) for arm in POLICIES]
        self.assertTrue(all(x['source_expert_frozen'] for x in records))
        self.assertTrue(all((x['ordinary_labels'],x['witness_labels'])==(12,20) for x in records))
        self.assertEqual(len({x['partition_sha256'] for x in records}),1)
        self.assertEqual(records[0]['query_sequence'],records[1]['query_sequence'])
        self.assertEqual(records[2]['query_sequence'],records[3]['query_sequence'])


if __name__=='__main__':
    unittest.main()
