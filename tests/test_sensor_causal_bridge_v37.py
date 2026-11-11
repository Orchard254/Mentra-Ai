"""V37 development-only neuro-symbolic observation and confidence integrity tests."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
import random
import unittest
from unittest.mock import patch
import torch
from mentra import sensor_causal_bridge_v37 as v
from mentra import causal_world_v36 as c


class TestV37NeuroSymbolicBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=v.DEV_SEEDS[0]
        cls.codec=v.ObservationCodec(cls.seed)
        cls.decoder,cls.meta=v.calibrate(cls.seed,cls.codec,'neural')
        cls.neural=v.run_arm(cls.seed,'neural')
        cls.shifted=v.run_arm(cls.seed,'sensor_shift')
        cls.guarded=v.run_arm(cls.seed,'sensor_shift_guard')

    def test_new_world_generator_does_not_replay_v36_worlds(self):
        worlds=v.generate_worlds(self.seed)
        self.assertEqual(len(worlds),5)
        self.assertEqual(worlds,v.generate_worlds(self.seed))
        self.assertEqual([w.index for w in worlds],list(range(5)))
        self.assertNotEqual(tuple(w.equations for w in worlds),
                            tuple(w.equations for w in c.generate_worlds(c.DEV_SEEDS[0])))

    def test_dev_seeds_strictly_allowlisted(self):
        for seed in v.SEALED_SEEDS+(c.SEALED_SEEDS[0],0,-1):
            with self.assertRaises(ValueError):v.ObservationCodec(seed)
            with self.assertRaises(ValueError):v.generate_worlds(seed)
            with self.assertRaises(ValueError):v.run_arm(seed,'neural')
            with self.assertRaises(ValueError):v.run_development((seed,),('oracle',))

    def test_source_decoder_learns_from_separate_supervised_calibration(self):
        meta=self.meta
        self.assertEqual(meta['calibration_episodes'],48)
        self.assertEqual(meta['calibration_labeled_bits'],48*7)
        self.assertEqual(meta['calibration_optimizer_steps'],220)
        self.assertEqual(meta['calibration_label_presentations'],220*32*7)
        self.assertEqual(meta['unlabeled_calibration_validation_episodes'],16)
        self.assertEqual(meta['heldout_sensor_bits_total'],64*7)
        self.assertGreaterEqual(meta['heldout_sensor_bits_correct'],440)
        self.assertEqual(meta['source_reference_floats'],48*28)
        self.assertEqual(tuple(self.decoder.source_sensor_bank.shape),(48,28))

    def test_calibration_train_validation_and_test_state_ids_disjoint(self):
        states=list(range(128));random.Random(f'V37_CALIBRATION|{self.seed}').shuffle(states)
        train=set(states[:48]);validation=set(states[48:64]);test=set(states[64:])
        self.assertFalse(train&validation)
        self.assertFalse(train&test)
        self.assertFalse(validation&test)
        self.assertEqual(len(test),64)

    def test_sensor_is_nonlinear_mixture_not_explicit_bit_feature(self):
        rows=v.bit_matrix(torch.arange(16,dtype=torch.long))
        sensor=self.codec.sense(rows,nonce=33)
        self.assertEqual(tuple(sensor.shape),(16,28))
        self.assertTrue(bool(torch.isfinite(sensor).all()))
        self.assertFalse(torch.equal(sensor[:,:7],rows))
        self.assertFalse(torch.equal(sensor,self.codec.sense(rows,nonce=34)))
        self.assertTrue(torch.equal(sensor,self.codec.sense(rows,nonce=33)))
        with self.assertRaises(ValueError):self.codec.sense(rows[:,:6])

    def test_neural_oracle_does_not_use_direct_teacher_bit_query(self):
        world=v.generate_worlds(self.seed)[0]
        sensory=v.NeuralOracle(world,self.codec,self.decoder,'neural')
        with patch.object(c.World,'query',side_effect=AssertionError('DIRECT_TEACHER_LABEL_LEAK')):
            result=v.infer_node_blind(sensory,3,Counter(),'reuse_active')
        self.assertTrue(result['teacher_query_count']>0)
        self.assertEqual(sensory.oracle_labels_seen,0)
        self.assertEqual(sensory.sensor_frames,sensory.teacher_queries)
        self.assertEqual(sensory.prediction_errors,0)
        self.assertEqual(result['selected'],world.equations[0])

    def test_all_sensor_oracle_queries_respect_global_heldout_split(self):
        world=v.generate_worlds(self.seed)[0]
        proxy=v.NeuralOracle(world,self.codec,self.decoder,'neural')
        for node in range(c.N_ROOTS,c.N_NODES):
            v.infer_node_blind(proxy,node,Counter(),'reuse_active')
        for node,context in proxy.all_query_contexts:
            train,heldout=c.split_contexts(world.seed,world.index,node)
            self.assertIn(context,train)
            self.assertNotIn(context,heldout)
        node=3;_,holdout=c.split_contexts(world.seed,world.index,node)
        with self.assertRaises(ValueError):proxy.query(node,holdout[0])

    def test_decoder_weights_and_source_reference_buffers_stay_frozen(self):
        start=v.decoder_fingerprint(self.decoder)
        world=v.generate_worlds(self.seed)[0]
        observed=v.NeuralOracle(world,self.codec,self.decoder,'neural')
        v.infer_node_blind(observed,6,Counter(),'reuse_active')
        self.assertEqual(start,v.decoder_fingerprint(self.decoder))
        self.assertFalse(any(q.requires_grad for q in self.decoder.parameters()))
        self.assertTrue(self.neural['sensor_decoder_unchanged'])
        self.assertTrue(self.neural['stored_causal_models_unchanged'])

    def test_no_old_world_teacher_queries_in_later_worlds(self):
        history=[];original=v.NeuralOracle.query
        def track(obj,node,context):
            history.append(obj.index)
            return original(obj,node,context)
        with patch.object(v.NeuralOracle,'query',track):
            r=v.run_arm(self.seed,'neural')
        self.assertEqual(history,sorted(history))
        self.assertEqual(len(history),r['teacher_queries'])
        self.assertEqual(r['old_world_teacher_rehearsal'],0)

    def test_neural_matches_oracle_on_first_five_worlds(self):
        self.assertEqual(self.neural['intervention_total'],320)
        self.assertEqual(self.neural['intervention_correct'],320)
        self.assertEqual(self.neural['exact_nodes'],20)
        self.assertEqual(self.neural['teacher_queries'],117)
        self.assertEqual(self.neural['sensor_errors'],0)
        self.assertEqual(self.neural['calibration']['calibration_optimizer_steps'],220)

    def test_wrong_source_labels_break_causal_learning(self):
        correct=self.neural
        wrong=v.run_arm(self.seed,'shuffled')
        self.assertLess(wrong['intervention_correct'],correct['intervention_correct'])
        self.assertGreater(wrong['sensor_errors'],0)
        self.assertEqual(wrong['calibration']['calibration_labeled_bits'],correct['calibration']['calibration_labeled_bits'])
        self.assertEqual(wrong['total_optimizer_steps'],correct['total_optimizer_steps'])

    def test_untrained_sensor_control_no_direct_binary_supervision(self):
        control=v.run_arm(self.seed,'untrained')
        self.assertEqual(control['calibration']['calibration_labeled_bits'],0)
        self.assertEqual(control['total_optimizer_steps'],0)
        self.assertLess(control['intervention_correct'],self.neural['intervention_correct'])

    def test_equal_budget_linear_control_is_reported(self):
        linear=v.run_arm(self.seed,'linear')
        self.assertEqual(linear['calibration']['calibration_labeled_bits'],self.neural['calibration']['calibration_labeled_bits'])
        self.assertEqual(linear['total_optimizer_steps'],self.neural['total_optimizer_steps'])
        self.assertGreaterEqual(linear['intervention_correct'],290)

    def test_distribution_shift_crushes_sensor_to_causal_transfer(self):
        self.assertEqual(self.shifted['intervention_correct'],172)
        self.assertLess(self.shifted['exact_nodes'],self.neural['exact_nodes'])
        self.assertEqual([s['intervention_correct'] for s in self.shifted['stages'][:2]],[64,64])
        self.assertLess(sum(s['intervention_correct'] for s in self.shifted['stages'][2:]),64)

    def test_out_of_domain_guard_abstains_on_all_shifted_worlds(self):
        self.assertEqual(self.guarded['ood_abstained_worlds'],3)
        self.assertEqual([x['ood_abstention'] for x in self.guarded['stages']],[False,False,True,True,True])
        self.assertEqual(self.guarded['intervention_correct'],128)
        self.assertEqual(self.guarded['stages'][-1]['exact_nodes'],0)
        self.assertTrue(all(s['intervention_correct']==0 for s in self.guarded['stages'][2:]))

    def test_repeated_sensor_verification_charges_extra_frames(self):
        verified=v.run_arm(self.seed,'neural_verify')
        self.assertGreaterEqual(verified['sensor_frames'],verified['teacher_queries'])
        self.assertEqual(verified['calibration']['calibration_optimizer_steps'],self.neural['calibration']['calibration_optimizer_steps'])
        self.assertEqual(verified['teacher_queries'],self.neural['teacher_queries'])

    def test_readonly_retention_matrix_never_changes_stored_old_models(self):
        r=self.neural
        for i,s in enumerate(r['stages']):
            self.assertEqual(len(s['retention_matrix']),i+1)
            self.assertTrue(s['old_world_models_unchanged'])
            self.assertEqual(s['old_world_teacher_rehearsal'],0)
            for j in range(i+1):
                self.assertEqual(s['retention_matrix'][j],r['stages'][j]['retention_matrix'][j])
        self.assertTrue(v.chain_integrity_gate(r)['symbolic_retention'])

    def test_actual_costs_not_strictly_declining(self):
        gate=v.chain_integrity_gate(self.neural)
        self.assertTrue(gate['full_world_mastery'])
        self.assertTrue(gate['no_old_world_teacher_rehearsal'])
        self.assertFalse(gate['strictly_declining_teacher_queries'])
        self.assertFalse(gate['joint_bounded_subgate'])
        self.assertEqual(self.neural['training_episodes_plus_queries'],48+117)

    def test_injected_retention_failure_and_incomplete_mastery_fail_gates(self):
        clean=deepcopy(self.neural)
        clean['stages'][0]['teacher_queries']=25
        clean['stages'][1]['teacher_queries']=24
        clean['stages'][2]['teacher_queries']=23
        clean['stages'][3]['teacher_queries']=22
        clean['stages'][4]['teacher_queries']=21
        self.assertTrue(v.chain_integrity_gate(clean)['joint_bounded_subgate'])
        forgotten=deepcopy(clean)
        forgotten['stages'][4]['retention_matrix'][0]-=1
        self.assertFalse(v.chain_integrity_gate(forgotten)['symbolic_retention'])
        self.assertFalse(v.chain_integrity_gate(forgotten)['joint_bounded_subgate'])
        missed=deepcopy(clean)
        missed['stages'][4]['exact_nodes']=3
        self.assertFalse(v.chain_integrity_gate(missed)['full_world_mastery'])
        with self.assertRaises(ValueError):v.chain_integrity_gate({'stages':[]})

    def test_blind_inference_matches_original_oracle_model_and_queries(self):
        world=v.generate_worlds(self.seed)[0]
        observed=v.NeuralOracle(world,self.codec,None,'oracle')
        blind=v.infer_node_blind(observed,5,Counter(),'reuse_active')
        direct=c.infer_node(world,5,Counter(),'reuse_active')
        self.assertEqual(blind['selected'],direct['selected'])
        self.assertEqual(blind['teacher_query_count'],direct['teacher_query_count'])
        self.assertFalse(hasattr(observed,'equations'))
        with self.assertRaises(ValueError):v.infer_node_blind(observed,5,Counter(),'reuse_falsify')

    def test_uncertainty_guard_trades_coverage_for_no_in_domain_errors(self):
        guarded=v.run_arm(self.seed,'neural_uncertainty_guard')
        self.assertEqual(guarded['uncertainty_abstained_worlds'],1)
        self.assertEqual(guarded['accepted_worlds'],4)
        self.assertEqual(guarded['intervention_correct'],4*64)
        self.assertEqual(guarded['sensor_frames'],guarded['teacher_queries'])
        self.assertEqual(guarded['abstentions'],4)

    def test_triple_observation_does_not_erase_systematic_errors(self):
        # Longer observation is computationally more expensive and can still
        # make the same error on a poorly calibrated state representation.
        r=v.run_arm(55804,'neural_triplicate')
        self.assertEqual(r['sensor_frames'],3*r['teacher_queries'])
        self.assertEqual(r['sensor_errors'],1)
        self.assertLess(r['intervention_correct'],320)
        self.assertEqual(r['total_optimizer_steps'],self.neural['total_optimizer_steps'])

    def test_shift_guard_keeps_unshifted_worlds_and_blocks_shifted(self):
        self.assertEqual(self.guarded['accepted_worlds'],2)
        self.assertEqual(self.guarded['abstentions'],12)
        self.assertEqual([s['world_abstained'] for s in self.guarded['stages']],[False,False,True,True,True])
        self.assertTrue(self.guarded['stored_causal_models_unchanged'])

    def test_neural_calibration_data_not_available_to_v36_infer_node(self):
        world=v.generate_worlds(self.seed)[0]
        proxy=v.NeuralOracle(world,self.codec,self.decoder,'neural')
        # No source-bank labels, calibration records or native true bit values
        # are exposed as interface attributes to the symbolic learner.
        for key in ('calibration_labels','training_states','source_target_labels','teacher_transcript','equations'):
            self.assertFalse(hasattr(proxy,key))
        self.assertEqual(proxy.teacher_queries,0)
        v.infer_node_blind(proxy,4,Counter(),'reuse_active')
        self.assertGreater(proxy.sensor_frames,0)


if __name__=='__main__':unittest.main()
