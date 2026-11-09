"""V12 development regression and explicit impossibility controls; no fresh seeds."""
import unittest
from mentra.intervention_semantics import Meter, InterventionSemantics
from mentra.intervention_semantics_study import DEV_SEEDS, CASES, POLICIES, run_trial,run_study, setup


def new(mode='replicated'):
    return InterventionSemantics((Meter('a',3,'r0'),Meter('b',6,'r1'),
                                  Meter('c',7,'r2')),protocol=mode)


def fill(m, mask_override=None):
    while (q:=m.next_query()) is not None:
        name,bit,_,_=q
        mask=m._lookup[name].declared_mask if mask_override is None else mask_override[name]
        m.observe(*q,False,bool(mask & (1<<bit)))
    return m.seal()


class InterventionSemanticsTests(unittest.TestCase):
    def test_truthful_interventions_recover_three_masks(self):
        m=new(); report=fill(m)
        self.assertEqual(report['inferred_masks'],{'a':3,'b':6,'c':7})
        self.assertEqual(m.predict_delta('b',0b110),False)
        self.assertEqual(m.predict_delta('b',0b001),False)
        self.assertEqual(m.predict_delta('a',0b001),True)
        self.assertFalse(report['absolute_parity_orientation_identifiable'])

    def test_wrong_declaration_revised_using_only_differences(self):
        m=new()
        report=fill(m,{'a':2,'b':6,'c':7})
        self.assertEqual(report['inferred_masks']['a'],2)
        self.assertEqual(report['meter_status']['a'],'REVISED_FUNCTIONAL_MASK')
        self.assertEqual(report['raw_before_after_history_saved'],0)

    def test_replicated_cost_is_four_times_single(self):
        a,b=new('single'),new('replicated')
        fill(a); fill(b)
        self.assertEqual((a.action_activations,b.action_activations),(9,36))
        self.assertEqual((a.meter_reads,b.meter_reads),(18,72))

    def test_refuses_shared_declared_root(self):
        with self.assertRaisesRegex(ValueError,'THREE_DECLARED_INDEPENDENT'):
            InterventionSemantics((Meter('a',3,'r0'),Meter('b',6,'r0'),
                                   Meter('c',7,'r2')),protocol='single')

    def test_refuses_duplicate_names(self):
        with self.assertRaisesRegex(ValueError,'THREE_DECLARED_INDEPENDENT'):
            InterventionSemantics((Meter('a',3,'r0'),Meter('a',6,'r1'),
                                   Meter('c',7,'r2')),protocol='single')

    def test_strict_meter_types(self):
        for bad in (True,0,8,2.0):
            with self.assertRaisesRegex(ValueError,'INVALID_METER'):
                Meter('valid',bad,'root')

    def test_rejects_unknown_protocol(self):
        with self.assertRaisesRegex(ValueError,'INVALID_INTERVENTION_PROTOCOL'):
            new('unsupported')

    def test_bad_probe_does_not_charge_cost(self):
        m=new()
        with self.assertRaisesRegex(ValueError,'UNSCHEDULED_CHALLENGE'):
            m.observe('a',3,'primary',0,False,False)
        with self.assertRaisesRegex(ValueError,'INVALID_SENSOR_BITS'):
            m.observe('a',0,'primary',0,0,False)
        self.assertEqual(m.report()['action_activations'],0)

    def test_duplicate_probe_and_postseal_fail(self):
        m=new('single'); m.observe('a',0,'primary',0,False,True)
        with self.assertRaisesRegex(ValueError,'DUPLICATE_CHALLENGE'):
            m.observe('a',0,'primary',0,False,True)
        m.seal()
        with self.assertRaisesRegex(ValueError,'SEALED_CHALLENGE'):
            m.observe('b',0,'primary',0,False,True)
        with self.assertRaisesRegex(ValueError,'ALREADY_SEALED'):
            m.seal()

    def test_partial_calibration_abstains_not_fills_gaps(self):
        m=new('single')
        m.observe('a',0,'primary',0,False,True)
        report=m.seal()
        self.assertEqual(report['meter_status']['a'],'INCOMPLETE_ABSTAIN')
        self.assertIsNone(m.predict_delta('a',1))

    def test_disagreement_between_actuators_abstains(self):
        m=new('replicated')
        while (q:=m.next_query()) is not None:
            name,bit,variant,ctx=q
            delta=bool(m._lookup[name].declared_mask & (1<<bit))
            if name=='a' and bit==0 and variant=='primary': delta=not delta
            m.observe(*q,False,delta)
        self.assertEqual(m.seal()['meter_status']['a'],'ACTION_OR_CONTEXT_CONFLICT_ABSTAIN')
        self.assertIsNone(m.predict_delta('a',1))
        self.assertIsNotNone(m.predict_delta('b',1))

    def test_constant_meter_abstains(self):
        m=new('single')
        report=fill(m,{'a':0,'b':6,'c':7})
        self.assertEqual(report['meter_status']['a'],'NON_DISCRIMINATIVE_ABSTAIN')

    def test_unsealed_cannot_predict(self):
        self.assertIsNone(new().predict_delta('a',1))

    def test_out_of_domain_transition_rejected(self):
        m=new()
        with self.assertRaisesRegex(ValueError,'INVALID_CHANGE_SIGNATURE'):
            m.predict_delta('a',8)
        with self.assertRaisesRegex(ValueError,'UNKNOWN_METER'):
            m.predict_delta('absent',1)

    def test_honest_all_dev_conditions(self):
        for p in POLICIES:
            r=run_trial(DEV_SEEDS[0],'HONEST',p)
            self.assertEqual((r['correct'],r['covered']),(84,84))

    def test_declared_mask_is_revised_correctly(self):
        for p in POLICIES:
            r=run_trial(DEV_SEEDS[0],'WRONG_DECLARED_MASK',p)
            self.assertEqual((r['correct'],r['covered']),(84,84))
            self.assertEqual(r['revised_meters'],1)

    def test_one_actuator_swap_exposed_only_by_replication(self):
        a=run_trial(DEV_SEEDS[0],'PRIMARY_ACTUATOR_SWAP','single')
        b=run_trial(DEV_SEEDS[0],'PRIMARY_ACTUATOR_SWAP','replicated')
        self.assertGreater(a['wrong'],0)
        self.assertEqual(b['wrong'],0)
        self.assertEqual(b['abstaining_meters'],1)

    def test_context_shift_exposed_only_by_replication(self):
        a=run_trial(DEV_SEEDS[0],'CONTEXT_DEPENDENT_METER','single')
        b=run_trial(DEV_SEEDS[0],'CONTEXT_DEPENDENT_METER','replicated')
        self.assertGreater(a['wrong'],0)
        self.assertEqual(b['wrong'],0)
        self.assertEqual(b['abstaining_meters'],1)

    def test_inverted_absolute_output_still_relative_correct(self):
        r=run_trial(DEV_SEEDS[0],'INVERTED_SENSOR_OFFSET','replicated')
        self.assertEqual((r['correct'],r['covered']),(84,84))
        self.assertFalse(r['meter_report']['absolute_parity_orientation_identifiable'])

    def test_two_coordinated_swaps_are_not_detected(self):
        r=run_trial(DEV_SEEDS[0],'BOTH_ACTUATORS_SWAP','replicated')
        self.assertGreater(r['wrong'],0)
        self.assertEqual(r['abstaining_meters'],0)

    def test_coherent_fake_sensor_is_not_detected(self):
        r=run_trial(DEV_SEEDS[0],'COHERENT_FAKE_METER','replicated')
        self.assertGreater(r['wrong'],0)
        self.assertEqual(r['revised_meters'],0)

    def test_two_noop_actuators_are_not_identified(self):
        r=run_trial(DEV_SEEDS[0],'BOTH_ACTUATORS_NOOP','replicated')
        self.assertGreater(r['wrong'],0)

    def test_constant_sensor_coverage_is_partial_correct(self):
        r=run_trial(DEV_SEEDS[0],'CONSTANT_METER','replicated')
        self.assertEqual((r['correct'],r['covered']), (56,56))
        self.assertEqual(r['abstaining_meters'],1)

    def test_development_matrix_complete_and_no_old_examples(self):
        data=run_study(DEV_SEEDS)
        self.assertEqual(len(data['records']),3*len(CASES)*len(POLICIES))
        self.assertTrue(all(r['meter_report']['raw_before_after_history_saved']==0
                            and r['source_declared_masks_retained'] for r in data['records']))


if __name__=='__main__':unittest.main()
