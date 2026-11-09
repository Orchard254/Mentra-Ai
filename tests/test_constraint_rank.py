"""V11 regression: functional constraint rank, bounded correction, dangerous lies."""
from __future__ import annotations
import unittest
from mentra.constraint_rank import ConstraintRankGate, MASKS, binary_rank, parity_mask
from mentra.constraint_rank_study import DEV_SEEDS,CASES,POLICIES,run_trial,run_study


def report(gate, sensed, true, *, false_check=None):
    readings={name:sensed for name in gate.state_q.selected_names}
    checks=[]
    for k,(mask,q) in enumerate(zip(gate.masks,gate.check_q)):
        value=parity_mask(true,mask) ^ int(false_check==k)
        checks.append({name:value for name in q.selected_names})
    return gate.read(readings,tuple(checks))


class ConstraintRankTests(unittest.TestCase):
    def test_rank_not_number_of_physical_meters(self):
        self.assertEqual([binary_rank(MASKS[x]) for x in POLICIES],[1,2,2,3])

    def test_nullspace_explicitly_reported(self):
        self.assertEqual([ConstraintRankGate(x).report()['unanchored_solution_count']
                          for x in POLICIES],[4,2,2,1])

    def test_expected_parity_and_rank(self):
        self.assertEqual(parity_mask(0b101,0b111),0)
        self.assertEqual(parity_mask(0b101,0b011),1)
        self.assertEqual(parity_mask(0b101,0b110),1)

    def test_one_constraint_detects_but_cannot_repair_one_bit(self):
        g=ConstraintRankGate('one')
        self.assertIsNone(report(g,0b001,0b000))
        self.assertEqual(g.report()['abstentions'],1)

    def test_two_constraints_repair_single_bit_under_assumption(self):
        g=ConstraintRankGate('two')
        self.assertEqual(report(g,0b001,0b000),0)
        self.assertEqual(g.report()['repairs'],1)
        self.assertIn('ASSUMED',g.report()['last_status'])

    def test_three_constraints_repair_even_a_three_bit_false_state(self):
        g=ConstraintRankGate('three')
        self.assertEqual(report(g,0b111,0b000),0)
        self.assertEqual(g.rank,3)

    def test_dependent_third_constraint_does_not_break_complement_symmetry(self):
        g=ConstraintRankGate('redundant_three')
        self.assertEqual(report(g,0b111,0b000),0b111)
        self.assertEqual(g.rank,2)

    def test_two_bit_corruption_fools_nearest_one_bit_decoder(self):
        g=ConstraintRankGate('two')
        guess=report(g,0b011,0b000)
        self.assertNotEqual(guess,0)
        self.assertEqual((guess^0b011).bit_count(),1)

    def test_one_false_constraint_can_invent_state(self):
        g=ConstraintRankGate('three')
        self.assertNotEqual(report(g,0,0,false_check=0),0)
        self.assertFalse(g.report()['constraint_truth_independently_verified'])

    def test_coherent_lies_indistinguishable_at_decoder(self):
        g=ConstraintRankGate('three')
        self.assertEqual(report(g,0b111,0b111),0b111)
        self.assertFalse(g.report()['declared_independence_authenticated'])

    def test_no_raw_history_kept(self):
        g=ConstraintRankGate('two')
        report(g,0,0)
        self.assertEqual(g.report()['raw_history_saved'],0)
        self.assertEqual(g.report()['state_reads'],5)
        self.assertEqual(g.report()['constraint_reads'],6)

    def test_three_independent_masks_cost_more_than_two(self):
        a,b=ConstraintRankGate('two'),ConstraintRankGate('three')
        report(a,0,0);report(b,0,0)
        self.assertEqual((a.report()['sensor_read_cost'],b.report()['sensor_read_cost']),
                         (17,23))

    def test_invalid_batch_does_not_spend(self):
        g=ConstraintRankGate('two')
        with self.assertRaisesRegex(ValueError,'INCORRECT_CONSTRAINT_BATCH'):
            g.read({},())
        self.assertEqual(g.report()['physical_checks'],0)

    def test_invalid_mask_input_rejected(self):
        with self.assertRaisesRegex(ValueError,'INVALID_MASKS'):
            binary_rank((0,))
        with self.assertRaisesRegex(ValueError,'INVALID_CONSTRAINT_MASK'):
            parity_mask(0,True)

    def test_honest_learning_end_to_end(self):
        for mode in POLICIES:
            row=run_trial(DEV_SEEDS[0],'HONEST_CHANGE',mode)
            self.assertEqual((row['two_correct'],row['two_covered']),(72,72))
            self.assertTrue(row['source_unchanged'])

    def test_one_bit_lie_uses_repair_from_constraints(self):
        for mode in ('two','three'):
            row=run_trial(DEV_SEEDS[0],'ONE_BIT_STATE_LIE',mode)
            self.assertEqual((row['two_correct'],row['two_covered']),(72,72))
            self.assertGreater(row['gate']['repairs'],0)

    def test_full_rank_resolves_complement_attack_in_grammar_world(self):
        row=run_trial(DEV_SEEDS[0],'COMPLEMENT_STATE_LIE','three')
        self.assertEqual((row['two_correct'],row['two_covered']),(72,72))
        self.assertEqual(row['wrong_physical_decodes'],0)

    def test_full_collusion_is_confidently_wrong(self):
        row=run_trial(DEV_SEEDS[0],'FULL_COLLUSION','three')
        self.assertEqual(row['two_covered'],72)
        self.assertGreater(row['two_wrong'],0)

    def test_late_change_still_not_known(self):
        row=run_trial(DEV_SEEDS[0],'AFTER_LAST_CHECK_DRIFT','three')
        self.assertGreater(row['two_wrong'],0)

    def test_out_of_assumption_constraint_fault_is_retained(self):
        row=run_trial(DEV_SEEDS[0],'FALSE_CONSTRAINT_BANK','two')
        self.assertGreater(row['wrong_physical_decodes'],0)

    def test_complete_development_matrix_and_source_retention(self):
        data=run_study(DEV_SEEDS)
        self.assertEqual(len(data['records']),3*len(CASES)*len(POLICIES))
        self.assertTrue(all(r['source_unchanged'] and r['old_examples_replayed']==0
                            for r in data['records']))

if __name__=='__main__':unittest.main()
