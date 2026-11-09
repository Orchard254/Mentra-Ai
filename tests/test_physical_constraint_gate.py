"""V10 tests: assumption-bounded cross-modality falsification."""
import unittest
from mentra.active_system_id import ACTIONS, STATES
from mentra.evidence_quorum import Instrument
from mentra.physical_constraint_gate import PhysicalConstraintGate, parity
from mentra.physical_constraint_study import (DEV_SEEDS, CASES, POLICIES,
    state_instruments, parity_instruments, sensor_reports, laws, run_trial, run_study)


def gate(case='HONEST_CHANGE'):
    return PhysicalConstraintGate(state_instruments(), parity_instruments(case))


def observations(state=3, claimed=None):
    if claimed is None:
        claimed = parity(state)
    return ({f's{i}':state for i in range(5)},
            {f'p{i}':claimed for i in range(3)})


class ConstraintUnitTests(unittest.TestCase):
    seed=DEV_SEEDS[0]

    def test_parity_exact_but_only_one_bit(self):
        self.assertEqual([parity(s) for s in STATES], [0,1,1,0,1,0,0,1])

    def test_parity_rejects_boolean_state(self):
        with self.assertRaisesRegex(ValueError,'INVALID_THREE_BIT_STATE'):
            parity(True)

    def test_honest_cross_modal_agreement(self):
        g=gate()
        self.assertEqual(g.read(*observations(3)),3)
        r=g.report()
        self.assertEqual(r['state_sensor_reads'],5)
        self.assertEqual(r['parity_meter_reads'],3)
        self.assertEqual(r['total_read_cost'],11)
        self.assertFalse(r['absolute_physical_truth_certified'])
        self.assertFalse(r['physical_parity_law_independently_proven'])

    def test_unanimous_false_state_rejected_by_parity(self):
        g=gate()
        self.assertIsNone(g.read(*observations(3,claimed=1)))
        self.assertEqual(g.report()['cross_modal_contradictions'],1)
        self.assertIn('CONTRADICTION',g.report()['status'])

    def test_two_state_faults_tolerated_by_five_root_quorum(self):
        g=gate()
        sr,pr=observations(3)
        sr['s0']=2
        sr['s1']=2
        self.assertEqual(g.read(sr,pr),3)

    def test_one_parity_fault_tolerated_by_three_root_quorum(self):
        g=gate()
        sr,pr=observations(3)
        pr['p0']^=1
        self.assertEqual(g.read(sr,pr),3)

    def test_two_parity_faults_force_abstention(self):
        g=gate()
        sr,pr=observations(3)
        pr['p0']^=1
        pr['p1']^=1
        self.assertIsNone(g.read(sr,pr))

    def test_disclosed_shared_root_blocks_even_when_values_agree(self):
        g=gate('DISCLOSED_SHARED_ROOT')
        self.assertIsNone(g.read(*observations(3)))
        self.assertEqual(g.report()['status'],'UNAUTHENTICATED_OR_SHARED_DECLARED_ROOTS')

    def test_invalid_parity_batch_not_charged(self):
        g=gate()
        sr,pr=observations(3)
        pr['p1']=True
        with self.assertRaisesRegex(ValueError,'INVALID_PARITY_METER_READING'):
            g.read(sr,pr)
        self.assertEqual(g.report()['state_sensor_reads'],0)
        self.assertEqual(g.report()['parity_meter_reads'],0)

    def test_invalid_state_batch_not_charged(self):
        g=gate()
        sr,pr=observations(3)
        sr['s4']=8
        with self.assertRaisesRegex(ValueError,'INVALID_THREE_BIT_STATE'):
            g.read(sr,pr)
        self.assertEqual(g.report()['total_read_cost'],0)

    def test_wrong_portfolio_membership_rejected(self):
        g=gate()
        sr,pr=observations(3)
        del pr['p0']
        with self.assertRaisesRegex(ValueError,'MISSING_OR_UNREQUESTED'):
            g.read(sr,pr)

    def test_duplicate_device_identity_rejected_across_modalities(self):
        state=state_instruments()
        parity_devices=(Instrument('s0','p0',1),Instrument('q1','p1',1),
                        Instrument('q2','p2',1))
        with self.assertRaisesRegex(ValueError,'MODALITY_NAMES_MUST_BE_DISJOINT'):
            PhysicalConstraintGate(state,parity_devices)

    def test_consistent_parity_cannot_identify_true_state(self):
        g=gate()
        self.assertEqual(g.read(*observations(3)),3)
        # Both states have even parity; observations of parity alone cannot
        # distinguish 3 from 5, and a dishonest state-quorum may pick either.
        self.assertEqual(parity(3),parity(5))
        self.assertEqual(gate().read(*observations(5)),5)

    def test_cross_modal_catches_correlated_state_lie(self):
        weak=run_trial(self.seed,'COORDINATED_STATE_LIE','state_only')
        strong=run_trial(self.seed,'COORDINATED_STATE_LIE','cross_modal')
        self.assertGreater(weak['two_wrong'],0)
        self.assertEqual(strong['two_covered'],0)
        self.assertTrue(strong['globally_blocked'])
        self.assertGreater(strong['cross_modal_conflicts'],0)

    def test_both_modalities_colluding_still_confidently_wrong(self):
        strong=run_trial(self.seed,'BOTH_MODALITIES_COLLUSIVE','cross_modal')
        self.assertEqual(strong['two_covered'],72)
        self.assertGreater(strong['two_wrong'],0)
        self.assertEqual(strong['cross_modal_conflicts'],0)

    def test_parity_preserving_lie_still_confidently_wrong(self):
        strong=run_trial(self.seed,'PARITY_PRESERVING_LIE','cross_modal')
        self.assertEqual(strong['two_covered'],72)
        self.assertGreater(strong['two_wrong'],0)
        self.assertEqual(strong['cross_modal_conflicts'],0)

    def test_post_verification_drift_still_fails(self):
        strong=run_trial(self.seed,'POST_VERIFICATION_DRIFT','cross_modal')
        self.assertEqual(strong['two_covered'],72)
        self.assertGreater(strong['two_wrong'],0)

    def test_independent_root_declared_not_authenticated(self):
        g=gate()
        self.assertFalse(g.report()['independence_authenticated'])
        self.assertTrue(g.report()['all_declared_roots_separate'])

    def test_development_matrix_preserves_frozen_sources(self):
        result=run_study(DEV_SEEDS)
        self.assertEqual(len(result['records']),len(DEV_SEEDS)*len(CASES)*len(POLICIES))
        self.assertTrue(all(r['original_fingerprint_unchanged'] for r in result['records']))
        self.assertTrue(all(r['raw_old_examples_replayed']==0 for r in result['records']))

    def test_both_policies_same_action_count_when_no_conflict(self):
        a=run_trial(self.seed,'HONEST_CHANGE','state_only')
        b=run_trial(self.seed,'HONEST_CHANGE','cross_modal')
        self.assertEqual(a['target_interventions'],b['target_interventions'])
        self.assertEqual(b['parity_sensor_reads'],3*b['target_interventions'])
        self.assertEqual(b['state_sensor_reads'],5*b['target_interventions'])
        self.assertEqual(a['parity_sensor_reads'],0)
        self.assertGreater(b['total_sensor_read_cost'],a['total_sensor_read_cost'])


if __name__=='__main__':unittest.main()
