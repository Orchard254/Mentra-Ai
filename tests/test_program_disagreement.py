"""V27 development-only invariants. No fresh reserved seed is evaluated here."""
import unittest
from mentra.blind_reuse import STATES
from mentra.circuit_invention import CircuitInventionPatch
from mentra.program_disagreement import ProgramDisagreementPatch, program_index
from mentra.program_disagreement_study import (
    DEV_SEEDS, FRESH_SEEDS, CASES, POLICIES, split, label,
    hidden_choices, train_native, trial,
)

SEED, REPLICATE = DEV_SEEDS[0], 0
PART = split(SEED, REPLICATE)
BANK = tuple((s >> 1) & 1 for s in STATES)


def make(cls, case='PARITY3', policy='patch_active'):
    ordinary = tuple((s, label(BANK,s,case,seed=SEED,replicate=REPLICATE,
                                phase='ordinary')) for s in PART['ordinary_states'])
    return cls(BANK, ordinary, PART['witness_states'], policy=policy, seed=SEED)


def run_labels(gate, case):
    queries=[]
    for i in range(20):
        q=gate.next_query()
        queries.append(q)
        gate.observe(q,label(BANK,q,case,seed=SEED,replicate=REPLICATE,
                             phase='witness',query_index=i))
    return queries


class ProgramDisagreementTests(unittest.TestCase):
    def test_index_covers_all_programs(self):
        at, levels, full = program_index()
        self.assertEqual(full.bit_count(),36354)
        self.assertEqual(tuple(x.bit_count() for x in levels),(14,150,2280,33910))
        self.assertEqual(len(at),64)

    def test_bitset_matches_circuit_truth_for_all_states(self):
        from mentra.circuit_invention import enumerate_circuits
        tables=[t for level in enumerate_circuits() for t,expr in level]
        masks,_,_=program_index()
        for s in range(64):
            for i in (0,1,12,400,12000,36353):
                self.assertEqual(bool(masks[s] & (1<<i)),bool(tables[i] & (1<<s)))

    def test_reservations_disjoint(self):
        self.assertEqual(len(DEV_SEEDS),3)
        self.assertEqual(len(FRESH_SEEDS),5)
        self.assertFalse(set(DEV_SEEDS) & set(FRESH_SEEDS))
        self.assertEqual((len(CASES),len(POLICIES)),(12,4))

    def test_split_independent_of_teacher_case_and_hidden_rule(self):
        for seed in DEV_SEEDS:
            for replica in range(6):
                p=split(seed,replica)
                self.assertEqual(p['selection_inputs'],('seed',))
                self.assertFalse(p['teacher_rule_used'])
                self.assertFalse(p['future_request_used_for_witness_selection'])
                self.assertEqual(len(set(p['ordinary_states']+p['witness_states']+
                                         p['future_request_states'])),64)
                for case in CASES:
                    self.assertEqual(split(seed,replica),p)

    def test_old_fixed_queries_unchanged(self):
        a=make(CircuitInventionPatch,'PARITY4','patch_fixed')
        b=make(ProgramDisagreementPatch,'PARITY4','patch_fixed')
        self.assertEqual(run_labels(a,'PARITY4'),run_labels(b,'PARITY4'))
        self.assertEqual(a.survivors,b.survivors)
        for s in PART['future_request_states']:
            self.assertEqual(a.predict(s),b.predict(s))

    def test_active_old_queries_unchanged_when_rule_remains_consistent(self):
        a=make(CircuitInventionPatch,'UNCHANGED')
        b=make(ProgramDisagreementPatch,'UNCHANGED')
        self.assertEqual(run_labels(a,'UNCHANGED'),run_labels(b,'UNCHANGED'))
        self.assertEqual(b.report()['program_query_count'],0)
        for s in PART['future_request_states']:
            self.assertEqual(a.predict(s),b.predict(s))

    def test_active_selects_program_disagreement_queries(self):
        a=make(CircuitInventionPatch,'PARITY3')
        b=make(ProgramDisagreementPatch,'PARITY3')
        legacy=run_labels(a,'PARITY3')
        active=run_labels(b,'PARITY3')
        self.assertNotEqual(legacy,active)
        self.assertGreater(b.report()['program_query_count'],0)

    def test_heldout_parity3_truth(self):
        b=make(ProgramDisagreementPatch,'PARITY3')
        run_labels(b,'PARITY3')
        for s in PART['future_request_states']:
            predicted=b.predict(s)
            if predicted is not None:
                self.assertEqual(predicted,label(BANK,s,'PARITY3',seed=SEED,
                                        replicate=REPLICATE,phase='evaluation'))

    def test_heldout_parity4_truth(self):
        b=make(ProgramDisagreementPatch,'PARITY4')
        run_labels(b,'PARITY4')
        for s in PART['future_request_states']:
            predicted=b.predict(s)
            if predicted is not None:
                self.assertEqual(predicted,label(BANK,s,'PARITY4',seed=SEED,
                                        replicate=REPLICATE,phase='evaluation'))

    def test_no_extra_labels_or_future_preview(self):
        b=make(ProgramDisagreementPatch,'PARITY4')
        run_labels(b,'PARITY4')
        report=b.report()
        self.assertEqual(report['ordinary_labels'],12)
        self.assertEqual(report['witness_labels'],20)
        self.assertEqual(report['additional_teacher_queries'],0) if 'additional_teacher_queries' in report else None
        self.assertEqual(report['future_request_preview'],0)
        self.assertEqual(report['retained_labeled_rows'],0)

    def test_random_labels_abstain(self):
        b=make(ProgramDisagreementPatch,'HASHED_RANDOM')
        run_labels(b,'HASHED_RANDOM')
        self.assertTrue(all(b.predict(s) is None for s in PART['future_request_states']))

    def test_one_false_witness_abstains(self):
        b=make(ProgramDisagreementPatch,'ONE_FALSE_WITNESS')
        run_labels(b,'ONE_FALSE_WITNESS')
        self.assertEqual(b.confirmed_disagreements,1)
        self.assertTrue(all(b.predict(s) is None for s in PART['future_request_states']))

    def test_external_invalidation_prevents_predictions(self):
        b=make(ProgramDisagreementPatch,'PARITY3')
        run_labels(b,'PARITY3')
        b.invalidate()
        self.assertTrue(all(b.predict(s) is None for s in PART['future_request_states']))

    def test_invalid_future_state_rejected(self):
        b=make(ProgramDisagreementPatch,'PARITY3')
        run_labels(b,'PARITY3')
        with self.assertRaises(ValueError):
            b.predict(True)
        with self.assertRaises(ValueError):
            b.predict(PART['ordinary_states'][0])

    def test_native_neural_matched_budget_and_hashes(self):
        net=train_native(SEED)
        self.assertEqual((net['source_accuracy'],net['expert_accuracy']),(64,64))
        rows=[trial(SEED,REPLICATE,'PARITY3',policy,net) for policy in POLICIES]
        self.assertEqual(len({r['partition_sha256'] for r in rows}),1)
        self.assertTrue(all(r['neural_frozen'] for r in rows))
        self.assertTrue(all((r['ordinary_labels'],r['witness_labels'])==(12,20) for r in rows))
        self.assertEqual(rows[2]['query_sequence'],rows[3]['query_sequence'])

if __name__ == '__main__':
    unittest.main()
