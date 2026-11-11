"""V40 research-only causal intervention integrity and negative-result tests."""
from __future__ import annotations
from copy import deepcopy
from unittest.mock import patch
import unittest
import torch
from mentra import causal_contrast_v40 as v
from mentra import causal_world_v36 as c
from mentra import sensor_causal_bridge_v37 as sensor

class CausalContrastV40Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.seed=v.DEV_SEEDS[0]
        cls.worlds=v.worlds_for(cls.seed)
        cls.source=v.train_source(cls.seed)
        cls.shift=v.Codec(cls.seed,2)
        cls.lab=v.PhysicalLab(cls.worlds[2],cls.shift)
        cls.x,cls.y=v.training_data(cls.seed,cls.lab,24)
        cls.tune=v.fit(cls.seed,cls.source,cls.x,cls.y,'tune')
        cls.scratch=v.fit(cls.seed,cls.source,cls.x,cls.y,'scratch')

    def test_guard_protects_sealed_seeds(self):
        for seed in (*v.SEALED_SEEDS, *c.SEALED_SEEDS, 0, -2, 999999):
            with self.assertRaises(ValueError):v.Codec(seed)
            with self.assertRaises(ValueError):v.worlds_for(seed)
            with self.assertRaises(ValueError):v.train_source(seed)
            with self.assertRaises(ValueError):v.run_development(seeds=(seed,),domains=('related',),methods=('causal_contrast',))

    def test_zero_run_is_rejected(self):
        with self.assertRaises(ValueError):v.run_development(seeds=())
        with self.assertRaises(ValueError):v.run_development(seeds=(self.seed,self.seed))
        with self.assertRaises(ValueError):v.run_development(domains=('unknown',))

    def test_reused_synthetic_world_is_distinct_from_v39_world(self):
        from mentra import holdout_policy_v39 as old
        self.assertNotIn(self.seed,old.DEV_SEEDS)
        self.assertEqual(len(self.worlds),5)
        self.assertEqual(len({repr(w.equations) for w in self.worlds}),5)
        self.assertEqual(v.worlds_for(self.seed),self.worlds)

    def test_source_cost_explicit_and_frozen(self):
        self.assertEqual(len(v.source_plan(self.seed)[0]),48)
        self.assertEqual(sum(p.numel() for p in self.source.parameters()),1735)
        self.assertTrue(all(not p.requires_grad for p in self.source.parameters()))
        self.assertEqual(v.SOURCE_STEPS,220)

    def test_training_state_ids_separate_fit_and_selector(self):
        ids=v.action_ids(self.seed)
        self.assertEqual(len(ids),44)
        self.assertEqual(len(set(ids)),44)
        self.assertFalse(set(ids[:24])&set(ids[24:32]))
        self.assertFalse(set(ids[:32])&set(ids[32:44]))

    def test_fully_clamped_sensor_actions_not_hidden_structural_queries(self):
        lab=v.PhysicalLab(self.worlds[2],self.shift)
        with patch.object(c.World,'query',side_effect=AssertionError('HIDDEN_CAUSAL_TRUTH_USED')):
            x,y=lab.clamp(93)
        self.assertEqual(tuple(x.shape),(28,))
        self.assertEqual(tuple(y.shape),(7,))
        self.assertEqual(int(sum(int(bit)<<j for j,bit in enumerate(y))),93)
        self.assertEqual((lab.actions,lab.forced,lab.partial),(1,1,0))

    def test_partial_causal_intervention_does_not_reveal_unknown_bit(self):
        node,context=v.challenge_contexts(self.seed)[-1]
        lab=v.PhysicalLab(self.worlds[2],self.shift)
        with patch.object(c.World,'query',side_effect=AssertionError('HIDDEN_QUERY_USED')):
            obs=lab.target_free(node,context)
        self.assertIsInstance(obs,torch.Tensor)
        self.assertEqual(tuple(obs.shape),(28,))
        self.assertEqual((lab.actions,lab.forced,lab.partial),(1,0,1))

    def test_heldout_context_is_rejected_even_if_label_known_elsewhere(self):
        node=6
        heldout=c.split_contexts(self.seed,2,node)[1][0]
        with self.assertRaises(ValueError):self.lab.target_free(node,heldout)
        with self.assertRaises(ValueError):self.lab.target_free(2,0)

    def test_challenges_predeclared_from_current_world_training_pool(self):
        a=v.challenge_contexts(self.seed);b=v.challenge_contexts(self.seed)
        self.assertEqual(a,b)
        self.assertEqual([j for j,x in a],[3,4,5,6])
        for j,x in a:
            train,heldout=c.split_contexts(self.seed,2,j)
            self.assertIn(x,train);self.assertNotIn(x,heldout)

    def test_three_actions_per_contrast_no_causal_teacher_labels(self):
        lab=v.PhysicalLab(self.worlds[2],self.shift)
        v.training_data(self.seed,lab,24)
        with patch.object(c.World,'query',side_effect=AssertionError('FORBIDDEN_GROUND_TRUTH_QUERY')):
            out=v.contrast_experiment(self.seed,lab,self.tune,self.scratch)
        self.assertEqual(len(out['transcript']),4)
        self.assertEqual(out['extra_actions'],12)
        self.assertEqual(out['extra_partial_queries'],4)
        self.assertEqual((lab.actions,lab.forced,lab.partial),(36,32,4))

    def test_physical_match_recovers_outcome_on_this_dev_seed_posthoc(self):
        lab=v.PhysicalLab(self.worlds[2],self.shift)
        v.training_data(self.seed,lab,24)
        probe=v.contrast_experiment(self.seed,lab,self.tune,self.scratch)
        self.assertEqual(sum(z['inferred_bit']==self.worlds[2].query(z['node'],z['context'])
                             for z in probe['transcript']),4)

    def test_reusing_weights_is_not_free(self):
        src= sensor.decoder_fingerprint(self.source)
        for model in (self.tune,self.scratch):
            self.assertEqual(sum(p.numel() for p in model.parameters()),1735)
            self.assertNotEqual(src,sensor.decoder_fingerprint(model))
        self.assertEqual(src,sensor.decoder_fingerprint(self.source))

    def test_frozen_neural_source_during_world_induction(self):
        src=sensor.decoder_fingerprint(self.source)
        with patch.object(c.World,'query',side_effect=AssertionError('HIDDEN_LABEL_QUERY')):
            r=v.evaluate_world_chain(self.seed,self.worlds,self.source,self.shift,self.tune)
        self.assertEqual(len(r['worlds']),5)
        self.assertEqual(src,sensor.decoder_fingerprint(self.source))
        self.assertTrue(r['old_snapshots_immutable'])
        self.assertTrue(all(x['teacher_queries']>0 for x in r['worlds']))

    def test_first_two_worlds_use_original_decoder(self):
        src=sensor.decoder_fingerprint(self.source)
        result=v.evaluate_world_chain(self.seed,self.worlds,self.source,self.shift,self.tune)
        self.assertEqual(result['worlds'][0]['correct']+result['worlds'][1]['correct'],
                         v.evaluate_world_chain(self.seed,self.worlds,self.source,self.shift,self.scratch)['worlds'][0]['correct']+
                         v.evaluate_world_chain(self.seed,self.worlds,self.source,self.shift,self.scratch)['worlds'][1]['correct'])
        self.assertEqual(src,sensor.decoder_fingerprint(self.source))

    def test_invalid_physical_operations_are_blocked(self):
        lab=v.PhysicalLab(self.worlds[2],self.shift)
        for state in (128,-1,1.5,False):
            with self.assertRaises(ValueError):lab.clamp(state)
        with self.assertRaises(ValueError):lab.reference(3,0,2)
        with self.assertRaises(ValueError):v.contrast_experiment(self.seed,lab,self.tune,self.scratch,scoring='unknown')

    def test_action_labels_without_extra_hidden_bit(self):
        # 24 known full-state training clamps + 4 unknown-target outcomes +
        # 8 full-state forced contrast endpoints = 32*7 known actuator bits.
        self.assertEqual(v.N_FIT+2*v.N_PROBES,32)
        self.assertEqual(3*v.N_PROBES,12)
        self.assertEqual(32*7,224)

    def test_original_goal_gate_rejects_false_mastered_claim(self):
        full={'worlds':[{'world':i,'correct':64,'total':64,'exact':4,
               'teacher_queries':10-i,'abstained':False,'old_immutable':True}
               for i in range(5)],'old_snapshots_immutable':True,
               'world_label_rehearsal':0,'action_count':0}
        gate=v.strict_chain_gate(full)
        self.assertTrue(gate['full_mastery']);self.assertTrue(gate['strict_cost_decline'])
        self.assertTrue(gate['immutable_history']);self.assertTrue(gate['no_rehearsal'])
        self.assertFalse(gate['native_continual_plasticity'])
        self.assertFalse(gate['original_joint_goal'])

    def test_intentional_forgetting_and_misreported_rehearsal_fail(self):
        full={'worlds':[{'world':i,'correct':64,'total':64,'exact':4,
               'teacher_queries':10-i,'abstained':False,'old_immutable':True}
               for i in range(5)],'old_snapshots_immutable':True,
               'world_label_rehearsal':0,'action_count':0}
        broken=deepcopy(full);broken['worlds'][2]['old_immutable']=False
        self.assertFalse(v.strict_chain_gate(broken)['immutable_history'])
        broken=deepcopy(full);broken['world_label_rehearsal']=1
        self.assertFalse(v.strict_chain_gate(broken)['no_rehearsal'])
        broken=deepcopy(full);broken['worlds'][3]['correct']=50
        self.assertFalse(v.strict_chain_gate(broken)['full_mastery'])
        self.assertFalse(v.strict_chain_gate({'worlds':[]})['original_joint_goal'])

    def test_complete_one_seed_baselines_and_costs(self):
        methods=('fixed_tune24','fixed_scratch24','sensor_bce','causal_contrast','causal_contrast_guard','oracle_selection')
        out=v.run_one(self.seed,'related',methods=methods)
        self.assertEqual(out['causal_policy_physically_executed_actions'],36)
        rec={x['method']:x for x in out['records']}
        self.assertEqual(rec['causal_contrast']['action_count'],36)
        self.assertEqual(rec['causal_contrast']['action_known_bits'],224)
        self.assertEqual(rec['causal_contrast']['total_steps'],300)
        self.assertEqual(rec['fixed_tune24']['action_count'],24)
        self.assertEqual(rec['fixed_tune24']['total_steps'],260)
        self.assertEqual(rec['sensor_bce']['action_count'],32)
        self.assertEqual(rec['sensor_bce']['total_steps'],300)
        self.assertEqual(rec['causal_contrast']['world_label_rehearsal'],0)
        self.assertTrue(rec['causal_contrast']['old_snapshots_immutable'])
        self.assertFalse(v.strict_chain_gate(rec['causal_contrast'])['original_joint_goal'])

if __name__=='__main__':unittest.main()
