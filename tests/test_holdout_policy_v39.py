"""V39 focused tests: matched costs, blind model selection, abstention, gates."""
from __future__ import annotations
from copy import deepcopy
import unittest
from unittest.mock import patch
import torch
from mentra import holdout_policy_v39 as v
from mentra import causal_world_v36 as c
from mentra import action_calibration_v38 as v38
from mentra import sensor_causal_bridge_v37 as v37


class HoldoutPolicyV39Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.seed=v.DEV_SEEDS[0]
        cls.source,cls.meta=v.train_source(cls.seed)
        cls.worlds=v.worlds_for(cls.seed)
        cls.world=cls.worlds[2]
        cls.x,cls.y,cls.actions=v.action_dataset(cls.seed,cls.world,v.Codec(cls.seed,2))

    def test_protected_seed_barriers_do_not_open_new_test_cohort(self):
        for seed in (*v.SEALED_SEEDS,*v38.SEALED_SEEDS,*v37.SEALED_SEEDS,*c.SEALED_SEEDS,56001,0,999999):
            with self.assertRaises(ValueError):v.Codec(seed)
            with self.assertRaises(ValueError):v.worlds_for(seed)
            with self.assertRaises(ValueError):v.train_source(seed)
            with self.assertRaises(ValueError):v.action_plan(seed)
        with self.assertRaises(ValueError):v.run_development(seeds=(v.SEALED_SEEDS[0],),domains=('related',),policies=('noadapt',))

    def test_source_labeled_supervision_and_sgd_cost_included(self):
        self.assertEqual(self.meta['source_labeled_states'],48)
        self.assertEqual(self.meta['source_labeled_bits'],336)
        self.assertEqual(self.meta['source_steps'],220)
        self.assertEqual(self.meta['source_presentations'],220*32*7)
        self.assertEqual(self.meta['source_repeat_probe_frames'],4)
        self.assertEqual(sum(p.numel() for p in self.source.parameters()),1735)
        self.assertEqual(self.meta['source_fingerprint'],v37.decoder_fingerprint(self.source))

    def test_disjoint_worlds_new_and_heldout_causal_split(self):
        self.assertEqual(len(self.worlds),5)
        self.assertEqual(len(set(repr(w.equations) for w in self.worlds)),5)
        for world in self.worlds:
            for node in range(c.N_ROOTS,c.N_NODES):
                train,test=c.split_contexts(self.seed,world.index,node)
                self.assertTrue(set(train).isdisjoint(set(test)))
                self.assertTrue(set(train)|set(test)==set(range(1<<node)))
                self.assertTrue(all(parent<node for parent in world.equations[node-3].parents))

    def test_plan_valid_and_source_signature_first_four(self):
        ids=v.action_plan(self.seed)
        self.assertEqual(len(ids),v.ACTION_BUDGET)
        self.assertEqual(len(set(ids)),len(ids))
        self.assertEqual(ids[:4],v.source_plan(self.seed)[0][:4])
        self.assertEqual(ids,v.action_plan(self.seed))
        self.assertEqual(tuple(self.actions['selector_holdout_state_ids']),ids[-8:])
        self.assertEqual(set(ids[:-8])&set(ids[-8:]),set())

    def test_same_forced_observation_independent_of_hidden_equations(self):
        original=self.world
        eqs=tuple(c.Equation(e.parents,6 if e.truth_mask!=6 else 9) for e in original.equations)
        changed=c.World(original.seed,original.index,eqs,original.generator_op_family)
        codec=v.Codec(self.seed,2)
        a=v.Actuator(original,codec);b=v.Actuator(changed,codec)
        with patch.object(c.World,'query',side_effect=AssertionError('FORBIDDEN_HIDDEN_CAUSAL_LABEL')):
            x,y=a.force(55);xx,yy=b.force(55)
        self.assertTrue(torch.equal(x,xx));self.assertTrue(torch.equal(y,yy))
        self.assertEqual(a.transcript,[55]);self.assertEqual(a.n,1)

    def test_source_and_current_codec_new_seed_domain_fingerprints(self):
        ids=torch.tensor([0,15,32,127])
        bits=v37.bit_matrix(ids)
        base=v.Codec(self.seed,0).sense(bits,nonce=124)
        self.assertTrue(torch.equal(base,v.Codec(self.seed,0).sense(bits,nonce=124)))
        for domain in (1,2,3):
            self.assertFalse(torch.equal(base,v.Codec(self.seed,domain).sense(bits,nonce=124)))

    def test_sensor_shift_detected_from_four_known_actions(self):
        for domain in (1,2,3):
            x,y,_=v.action_dataset(self.seed,self.world,v.Codec(self.seed,domain),count=4)
            alarm,_,_,_,_=v38.shift_alarm(self.source,x,y)
            self.assertTrue(alarm)
        x,y,_=v.action_dataset(self.seed,self.world,v.Codec(self.seed,0),count=4)
        self.assertFalse(v38.shift_alarm(self.source,x,y)[0])

    def test_noadapt_collects_only_four_physical_interventions(self):
        result=v.assess_worlds(self.seed,'related','noadapt',self.source,self.meta,self.worlds)
        self.assertEqual(result['actions']['forced_clamps'],4)
        self.assertEqual(result['actions']['known_action_bits'],28)
        self.assertEqual(result['total_optimizer_steps'],220)
        self.assertEqual(result['source_decoder_unchanged'],True)

    def test_other_arms_collect_exact_same_32_actions(self):
        a=v.action_dataset(self.seed,self.world,v.Codec(self.seed,2))
        b=v.action_dataset(self.seed,self.world,v.Codec(self.seed,2))
        self.assertTrue(torch.equal(a[0],b[0]));self.assertTrue(torch.equal(a[1],b[1]))
        self.assertEqual(a[2]['action_plan_sha256'],b[2]['action_plan_sha256'])
        self.assertEqual(a[2]['forced_actions'],32)
        self.assertEqual(a[2]['forced_known_bits'],224)

    def test_fixed24_uses_fewer_actions_than_pairwise_comparison(self):
        world=self.worlds[2]
        source=self.source
        for mode in ('fixed_tune24','fixed_scratch24'):
            result=v.assess_worlds(self.seed,'related',mode,source,self.meta,self.worlds)
            self.assertEqual(result['actions']['forced_clamps'],24)
            self.assertEqual(result['actions']['known_action_bits'],168)
            self.assertEqual(result['adapter']['fit_states'],24)
            self.assertEqual(result['total_optimizer_steps'],260)
        result=v.assess_worlds(self.seed,'related','race_12_28',source,self.meta,self.worlds)
        self.assertEqual(result['actions']['forced_clamps'],32)
        self.assertEqual(result['total_optimizer_steps'],272)

    def test_race_selected_model_is_identical_to_fixed24_if_same_mode(self):
        _,meta=v.adapt_policy(self.seed,self.source,self.x,self.y,'race_12_28',(1.,)*4)
        chosen,_=v.adapt_policy(self.seed,self.source,self.x,self.y,'race_12_28',(1.,)*4)
        fixed=v.fit_single(self.seed,self.source,self.x[:-8],self.y[:-8],meta['choice'],40)
        self.assertEqual(v37.decoder_fingerprint(chosen),v37.decoder_fingerprint(fixed))
        self.assertEqual(meta['choice'],'tune')

    def test_blind_causal_inference_never_uses_world_query_labels(self):
        with patch.object(c.World,'query',side_effect=AssertionError('V39_WORLD_QUERY_FORBIDDEN')):
            r=v.assess_worlds(self.seed,'related','race_12_28',self.source,self.meta,self.worlds)
        self.assertEqual(r['correct'],320)

    def test_race_has_24_fit_8_untrained_holdout_states(self):
        observed=[]
        original=v.optim_steps
        def audit(model,opt,x,y,seed,n_steps,*,offset=0):
            observed.append((len(x),len(y),n_steps,offset))
            return original(model,opt,x,y,seed,n_steps,offset=offset)
        with patch.object(v,'optim_steps',side_effect=audit):
            _,meta=v.adapt_policy(self.seed,self.source,self.x,self.y,'race_12_28',(1.,)*4)
        self.assertEqual([x[0] for x in observed],[24,24,24])
        self.assertEqual(sum(x[2] for x in observed),52)
        self.assertEqual([x[3] for x in observed],[0,0,12])
        self.assertEqual(meta['fit_states'],24)
        self.assertEqual(meta['holdout_states'],8)
        self.assertEqual(meta['total_update_steps'],52)

    def test_fixed_and_paired_full_charge_all_gradient_paths(self):
        for mode in ('fixed_tune32','fixed_scratch32','anchor_heuristic32'):
            _,meta=v.adapt_policy(self.seed,self.source,self.x,self.y,mode,(1.,)*4)
            self.assertEqual(meta['fit_states'],32)
            self.assertEqual(meta['holdout_states'],0)
            self.assertEqual(meta['total_update_steps'],40)
        _,meta=v.adapt_policy(self.seed,self.source,self.x,self.y,'paired_full40',(1.,)*4)
        self.assertEqual(meta['total_update_steps'],80)
        self.assertEqual(meta['fit_states'],24)
        self.assertEqual(meta['holdout_states'],8)

    def test_val_loss_never_run_with_gradients_enabled(self):
        with patch.object(v.F,'binary_cross_entropy_with_logits',wraps=v.F.binary_cross_entropy_with_logits) as traced:
            result=v.validation_loss(self.source,self.x[-8:],self.y[-8:])
        self.assertGreater(result,0.)
        self.assertTrue(torch.is_grad_enabled())  # no leaking global grad state
        self.assertFalse(traced.call_args_list[0].args[0].requires_grad)

    def test_selection_uses_only_current_action_data_and_not_hidden_world_truth(self):
        with patch.object(c.World,'query',side_effect=AssertionError('NO_TUTOR')), \
             patch.object(c,'intervention_accuracy',side_effect=AssertionError('NO_HELDOUT_SCORING')):
            _,meta=v.adapt_policy(self.seed,self.source,self.x,self.y,'race_12_28',(1.,)*4)
        self.assertIn(meta['choice'],('tune','scratch'))
        self.assertEqual(meta['selection_kind'],'paired_heldout_sensor_bce')

    def test_source_fingerprint_survives_both_adapters(self):
        original=v37.decoder_fingerprint(self.source)
        for mode in ('tune','scratch'):
            candidate=v.fit_single(self.seed,self.source,self.x[:-8],self.y[:-8],mode,12)
            self.assertNotEqual(v37.decoder_fingerprint(candidate),original)
            self.assertEqual(v37.decoder_fingerprint(self.source),original)

    def test_invalid_actions_and_policies_are_rejected(self):
        with self.assertRaises(ValueError):v.action_dataset(self.seed,self.world,v.Codec(self.seed),count=7)
        with self.assertRaises(ValueError):v.Actuator(self.world,v.Codec(self.seed)).force(128)
        with self.assertRaises(ValueError):v.Actuator(self.world,v.Codec(self.seed)).force(True)
        with self.assertRaises(ValueError):v.adapt_policy(self.seed,self.source,self.x,self.y,'oracle',(1.,)*4)
        with self.assertRaises(ValueError):v.adapt_policy(self.seed,self.source,self.x,self.y,'race_12_28',(1.,)*3)
        with self.assertRaises(ValueError):v.run_development(domains=('mystery',),policies=('noadapt',),seeds=(self.seed,))

    def test_abstention_gate_fires_on_insufficient_loss_separation(self):
        with patch.object(v,'validation_loss',return_value=.30):
            _,meta=v.adapt_policy(self.seed,self.source,self.x,self.y,'race_guard',(1.,)*4)
        self.assertTrue(meta['abstain'])
        self.assertEqual(meta['total_update_steps'],24)
        self.assertEqual(meta['holdout_states'],8)

    def test_forgetting_mutation_is_rejected(self):
        record=v.assess_worlds(self.seed,'related','fixed_tune32',self.source,self.meta,self.worlds)
        clean=v.strict_chain_gate(record)
        self.assertTrue(clean['old_models_and_predictions_retained'])
        self.assertTrue(clean['zero_old_teacher_rehearsal'])
        injected=deepcopy(record)
        injected['stages'][4]['retention_matrix'][0]=15
        self.assertFalse(v.strict_chain_gate(injected)['old_models_and_predictions_retained'])

    def test_false_mastery_and_decreasing_cost_fail_joint_goal(self):
        record=v.assess_worlds(self.seed,'related','race_12_28',self.source,self.meta,self.worlds)
        gate=v.strict_chain_gate(record)
        self.assertTrue(gate['full_five_world_mastery'])
        self.assertFalse(gate['strictly_declining_interventions'])
        self.assertFalse(gate['original_joint_goal'])
        injected=deepcopy(record);injected['stages'][1]['correct']=0
        self.assertFalse(v.strict_chain_gate(injected)['full_five_world_mastery'])
        with self.assertRaises(ValueError):v.strict_chain_gate({'stages':[{}]})

    def test_old_causal_world_labels_never_used_to_train_decoder(self):
        record=v.assess_worlds(self.seed,'intermediate','race_12_28',self.source,self.meta,self.worlds)
        self.assertEqual(record['old_world_teacher_examples_rehearsed'],0)
        self.assertTrue(all(x['old_world_rehearsal']==0 for x in record['stages']))
        self.assertTrue(record['source_decoder_unchanged'])
        self.assertTrue(record['old_world_models_unchanged'])

if __name__=='__main__':unittest.main()
