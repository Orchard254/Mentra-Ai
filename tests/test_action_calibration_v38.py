"""V38 focused tests. Seed protection, blind updates, no-rehearsal and negative gates.

Run: OMP_NUM_THREADS=2 PYTHONPATH=. python -m unittest tests.test_action_calibration_v38 -v
"""
from __future__ import annotations
from copy import deepcopy
from unittest.mock import patch
import inspect
import unittest
import torch
from mentra import action_calibration_v38 as v
from mentra import causal_world_v36 as c
from mentra import sensor_causal_bridge_v37 as v37

class ActionCalibrationV38Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.seed=v.DEV_SEEDS[0]
        cls.source,cls.meta=v.init_source(cls.seed,v.Codec(cls.seed))
        cls.world=v.generated_worlds(cls.seed)[2]

    def test_protected_seeds_do_not_start_experiment(self):
        for seed in v.SEALED_SEEDS+c.SEALED_SEEDS+v37.SEALED_SEEDS+(55801,999999,):
            with self.assertRaises(ValueError):v.Codec(seed)
            with self.assertRaises(ValueError):v.generated_worlds(seed)
            with self.assertRaises(ValueError):v.evaluate_chain(seed,'stable')
        with self.assertRaises(ValueError):v.run_development(seeds=(v.SEALED_SEEDS[0],),arms=('stable',))

    def test_worlds_are_five_independent_testable_dags(self):
        worlds=v.generated_worlds(self.seed)
        self.assertEqual(len(worlds),5)
        self.assertEqual(len(set(repr(w.equations) for w in worlds)),5)
        for w in worlds:
            self.assertEqual(len(w.equations),4)
            self.assertTrue(all(all(parent<node for parent in eq.parents)
                           for node,eq in enumerate(w.equations,c.N_ROOTS)))

    def test_decoder_must_be_neural_not_truthy_linear_tuple(self):
        self.assertEqual(self.meta['source_params'],1735)
        self.assertEqual(sum(p.numel() for p in v37.Decoder(linear=True).parameters()),203)
        self.assertEqual(sum(p.numel() for p in self.source.parameters()),1735)
        sig=inspect.signature(v.evaluate_chain)
        self.assertIn('arm',sig.parameters)

    def test_source_label_cost_and_heldout_split(self):
        self.assertEqual(self.meta['source_labeled_episodes'],48)
        self.assertEqual(self.meta['source_labeled_bits'],336)
        self.assertEqual(self.meta['source_optimizer_steps'],220)
        self.assertEqual(self.meta['source_label_presentations'],49280)
        self.assertEqual(self.meta['source_repeat_anchor_frames'],4)
        self.assertEqual(self.meta['unlabeled_source_validation_episodes'],16)
        self.assertEqual(self.meta['source_heldout_scoring_frames'],64)
        self.assertEqual(self.meta['source_heldout_possible_bits'],64*7)

    def test_same_exact_action_same_sensors_up_to_noise(self):
        xs=v.Codec(self.seed)
        bits=v37.bit_matrix(torch.tensor([42],dtype=torch.long))
        self.assertTrue(torch.equal(xs.sense(bits,nonce=112),xs.sense(bits,nonce=112)))
        self.assertFalse(torch.equal(xs.sense(bits,nonce=112),xs.sense(bits,nonce=113)))
        self.assertEqual(tuple(xs.sense(bits).shape),(1,28))

    def test_codec_validates_states_and_domains(self):
        with self.assertRaises(ValueError):v.Codec(self.seed,domain=4)
        with self.assertRaises(ValueError):v.Codec(self.seed).sense(torch.ones(1,8))
        with self.assertRaises(ValueError):v.Codec(self.seed).sense(torch.full((1,7),2.0))

    def test_action_clamps_every_node_and_is_independent_of_equation(self):
        original=self.world
        changed=c.World(original.seed,original.index,tuple(
            c.Equation(eq.parents,6 if eq.truth_mask!=6 else 9) for eq in original.equations),
            original.generator_op_family)
        arm=v.Codec(self.seed,domain=2)
        a=v.Actuator(original,arm);b=v.Actuator(changed,arm)
        state=91
        x,y=a.full_clamp(state);xx,yy=b.full_clamp(state)
        self.assertTrue(torch.equal(x,xx))
        self.assertTrue(torch.equal(y,yy))
        self.assertEqual(a.known_labels,7)
        self.assertEqual(a.actions,1)

    def test_actuator_does_not_request_hidden_equation_teacher(self):
        with patch.object(c.World,'query',side_effect=AssertionError('HIDDEN_OUTCOME_REQUEST')):
            x,y=v.Actuator(self.world,v.Codec(self.seed,domain=1)).full_clamp(37)
            self.assertEqual(tuple(x.shape),(28,))
            self.assertTrue(torch.equal(y,v37.bit_matrix(torch.tensor([37]))[0]))

    def test_bad_action_ids_fail(self):
        rig=v.Actuator(self.world,v.Codec(self.seed))
        for value in (-1,128,1.0,True):
            with self.assertRaises(ValueError):rig.full_clamp(value)

    def test_reference_probe_ids_are_stored_known_actions(self):
        ids=tuple(self.source.source_anchor_ids.tolist())
        self.assertEqual(v.state_plan(self.seed,16,'diverse')[:4],ids)
        self.assertEqual(v.state_plan(self.seed,32,'random')[:4],ids)
        self.assertEqual(len(set(v.state_plan(self.seed,32,'diverse'))),32)
        self.assertEqual(v.state_plan(self.seed,32,'diverse'),v.state_plan(self.seed,32,'diverse'))

    def test_invalid_action_plan_and_budget(self):
        for n in (0,3,8,13,64):
            with self.assertRaises(ValueError):v.state_plan(self.seed,n,'diverse')
        with self.assertRaises(ValueError):v.state_plan(self.seed,16,'guess')
        with self.assertRaises(ValueError):v.collect_action_data(self.seed,self.world,v.Codec(self.seed),7)

    def test_stable_sensor_never_triggers_anchor_alarm_on_development_cohort(self):
        for seed in v.DEV_SEEDS:
            model,_=v.init_source(seed,v.Codec(seed))
            w=v.generated_worlds(seed)[2]
            x,y,_=v.collect_action_data(seed,w,v.Codec(seed),4)
            flag,_,_,anchors,_=v.shift_alarm(model,x,y)
            self.assertFalse(flag)
            self.assertEqual(anchors,0)

    def test_drift_and_full_remap_detected_without_target_outcomes(self):
        for seed in v.DEV_SEEDS:
            model,_=v.init_source(seed,v.Codec(seed))
            w=v.generated_worlds(seed)[2]
            for domain in (1,2,3):
                x,y,_=v.collect_action_data(seed,w,v.Codec(seed,domain),4)
                flag,_,_,anchors,_=v.shift_alarm(model,x,y)
                self.assertTrue(flag)
                self.assertGreaterEqual(anchors,2)

    def test_source_action_noise_threshold_uses_source_only(self):
        threshold=self.source.source_anchor_threshold
        self.assertGreater(float(threshold),0.)
        self.assertLess(float(threshold),1.)
        self.assertEqual(tuple(self.source.source_sensor_bank.shape),(48,28))
        self.assertEqual(tuple(self.source.source_anchor_ids.shape),(4,))

    def test_recalibration_uses_only_action_labels_and_frozen_source(self):
        codec=v.Codec(self.seed,domain=2)
        x,y,meta=v.collect_action_data(self.seed,self.world,codec,16)
        source_hash=v37.decoder_fingerprint(self.source)
        new,info=v.adapt_decoder(self.seed,self.source,x,y,'drift_fast_tune_16')
        self.assertEqual(source_hash,v37.decoder_fingerprint(self.source))
        self.assertNotEqual(source_hash,v37.decoder_fingerprint(new))
        self.assertEqual(info['adapt_optimizer_steps'],40)
        self.assertEqual(info['adapt_bit_label_presentations'],40*32*7)
        self.assertEqual(meta['world_hidden_teacher_labels_used'],0)
        self.assertEqual(meta['action_clamps'],16)
        self.assertEqual(meta['known_action_bits'],112)
        self.assertEqual(info['adapted_parameters'],1735)

    def test_scratch_control_matched_steps_capacity_and_labels(self):
        x,y,_=v.collect_action_data(self.seed,self.world,v.Codec(self.seed,domain=2),32)
        a,aa=v.adapt_decoder(self.seed,self.source,x,y,'drift_fast_tune_32')
        b,bb=v.adapt_decoder(self.seed,self.source,x,y,'drift_fast_scratch_32')
        self.assertEqual(aa['adapt_optimizer_steps'],bb['adapt_optimizer_steps'])
        self.assertEqual(aa['adapted_parameters'],bb['adapted_parameters'])
        self.assertEqual(aa['adapt_bit_label_presentations'],bb['adapt_bit_label_presentations'])
        self.assertNotEqual(v37.decoder_fingerprint(a),v37.decoder_fingerprint(b))

    def test_wrong_source_labelling_produces_distinct_model(self):
        x,y,_=v.collect_action_data(self.seed,self.world,v.Codec(self.seed,domain=1),32)
        correct,_=v.adapt_decoder(self.seed,self.source,x,y,'shift_tune_32')
        wrong,_=v.adapt_decoder(self.seed,self.source,x,y,'shift_wrong_32')
        self.assertNotEqual(v37.decoder_fingerprint(correct),v37.decoder_fingerprint(wrong))

    def test_adaptive_choice_never_reads_hidden_causal_answers(self):
        self.assertEqual(v.select_adapter_from_anchor((1.2,1.4,1.1,1.7)),'tune')
        self.assertEqual(v.select_adapter_from_anchor((4.8,5.2,5.,6.)),'scratch')
        with self.assertRaises(ValueError):v.select_adapter_from_anchor((1,2,3))
        with self.assertRaises(ValueError):v.select_adapter_from_anchor((1,2,-1,4))

    def test_adaptive_selection_on_two_distinct_sensor_domains(self):
        for arm,expected in (('adaptive_drift_32','tune'),('adaptive_remap_32','scratch')):
            r=v.evaluate_chain(self.seed,arm)
            self.assertEqual(r['probe']['adaptive_selected_policy'],expected)
            self.assertEqual(r['calibration_action_clamps'],32)
            self.assertEqual(r['total_optimizer_steps'],260)
            self.assertTrue(r['old_source_decoder_unchanged'])
            self.assertTrue(r['old_world_models_unchanged'])

    def test_mid_shift_has_an_explicit_negative_control(self):
        adaptive=v.evaluate_chain(56002,'adaptive_mid_32')
        fresh=v.evaluate_chain(56002,'mid_scratch_32')
        self.assertLess(adaptive['causal_predictions_correct'],fresh['causal_predictions_correct'])
        self.assertEqual(adaptive['calibration_action_clamps'],fresh['calibration_action_clamps'])

    def test_evaluation_contexts_blocked_by_world_oracle(self):
        observer=v37.NeuralOracle(self.world,v.Codec(self.seed),self.source,'neural')
        node=6
        _,heldout=c.split_contexts(self.seed,self.world.index,node)
        with self.assertRaises(ValueError):observer.query(node,heldout[0])
        self.assertEqual(observer.teacher_queries,0)

    def test_complete_chain_accurate_retention_matrix_and_gate(self):
        r=v.evaluate_chain(self.seed,'adaptive_drift_32')
        self.assertEqual(len(r['stages']),5)
        self.assertTrue(all(len(s['retention_matrix'])==i+1 for i,s in enumerate(r['stages'])))
        self.assertTrue(r['old_source_decoder_unchanged'])
        self.assertTrue(r['old_world_models_unchanged'])
        self.assertEqual(r['old_world_labeled_examples_rehearsed'],0)
        gate=v.chain_integrity_gate(r)
        self.assertTrue(gate['immutable_old_worlds_and_source'])
        self.assertTrue(gate['no_past_world_labeled_rehearsal'])
        self.assertFalse(gate['strictly_declining_new_world_interventions'])

    def test_intentional_forgetting_and_false_mastery_must_fail(self):
        record={'old_source_decoder_unchanged':True,'old_world_models_unchanged':True,
                'old_world_labeled_examples_rehearsed':0,'calibration_action_clamps':4,'stages':[]}
        for k in range(5):
            record['stages'].append({'world':k,'retention_matrix':[64]*(k+1),
               'world_abstained':False,'exact_equations':4,'causal_predictions_correct':64,
               'teacher_queries':[30,25,20,15,10][k],'old_labeled_world_rehearsal':0})
        self.assertTrue(v.chain_integrity_gate(record)['joint_goal'])
        broken=deepcopy(record);broken['stages'][4]['retention_matrix'][0]=63
        self.assertFalse(v.chain_integrity_gate(broken)['joint_goal'])
        unmastered=deepcopy(record);unmastered['stages'][3]['causal_predictions_correct']=63
        self.assertFalse(v.chain_integrity_gate(unmastered)['joint_goal'])
        rehearsed=deepcopy(record);rehearsed['old_world_labeled_examples_rehearsed']=1
        self.assertFalse(v.chain_integrity_gate(rehearsed)['joint_goal'])

    def test_incomplete_chain_hard_fails(self):
        with self.assertRaisesRegex(ValueError,'RETENTION_MATRIX'):
            v.chain_integrity_gate({'stages':[{'retention_matrix':[64]}]})

    def test_chain_does_not_claim_completely_decreasing_costs(self):
        for arm in ('stable','drift_fast_tune_32','shift_fast_scratch_32'):
            r=v.evaluate_chain(self.seed,arm)
            self.assertFalse(v.chain_integrity_gate(r)['joint_goal'])

    def test_protect_duplicate_and_unknown_arms(self):
        with self.assertRaises(ValueError):v.run_development((self.seed,self.seed),('stable',))
        with self.assertRaises(ValueError):v.run_development((self.seed,),('not_an_arm',))

if __name__=='__main__':unittest.main()
