"""V36 focus: binary causal induction, global holdouts, falsification, accounting."""
from __future__ import annotations
from copy import deepcopy
from collections import Counter
import unittest
from unittest.mock import patch
from mentra import causal_world_v36 as m


class TestV36CausalWorld(unittest.TestCase):
    def test_generic_hypothesis_space_is_not_named_operator_lookup(self):
        self.assertEqual([len(m.enumeration(n)) for n in (3,4,5,6)],[38,70,112,164])
        for n in range(3,7):
            library=m.enumeration(n)
            self.assertEqual(len(library),len({h.signature(n) for h in library}))
            self.assertTrue(all(len(h.parents)<=2 for h in library))
            self.assertTrue(all(m.has_essential_parents(h) for h in library))

    def test_unseen_three_parent_parity_not_in_proposed_grammar(self):
        for n in (3,4,5,6):
            parity=m.Equation((0,1,2),0x96)
            self.assertFalse(any(h.signature(n)==parity.signature(n) for h in m.enumeration(n)))

    def test_worlds_are_acyclic_and_not_duplicate_hypotheses(self):
        worlds=m.generate_worlds(m.DEV_SEEDS[0])
        self.assertEqual(len(worlds),5)
        for world in worlds:
            self.assertEqual(len(world.equations),4)
            for k,eq in enumerate(world.equations,m.N_ROOTS):
                self.assertEqual(len(eq.parents),2)
                self.assertTrue(all(0<=parent<k for parent in eq.parents))
                self.assertEqual(eq.signature(k),next(h.signature(k) for h in m.enumeration(k) if h==eq))

    def test_determinism_and_distinct_world_indices(self):
        a=m.generate_worlds(55601)
        self.assertEqual(a,m.generate_worlds(55601))
        self.assertEqual([w.index for w in a],[0,1,2,3,4])

    def test_invalid_or_reserved_seeds_blocked(self):
        for seed in m.SEALED_SEEDS+(0,999999):
            with self.assertRaises(ValueError):m.generate_worlds(seed)
            with self.assertRaises(ValueError):m.run_chain(seed,'reuse_active')
            with self.assertRaises(ValueError):m.run_development((seed,),('fresh_active',))

    def test_global_holdout_contexts_never_in_teacher_query(self):
        world=m.generate_worlds(55601)[0]
        train,heldout=m.split_contexts(55601,world.index,6)
        self.assertTrue(set(train).isdisjoint(heldout))
        calls=[];original=m.World.query
        def audited(obj,node,context):
            assert context in m.split_contexts(obj.seed,obj.index,node)[0]
            calls.append((node,context))
            return original(obj,node,context)
        with patch.object(m.World,'query',audited):
            result=m.infer_node(world,6,Counter(),'reuse_falsify')
        self.assertEqual(result['teacher_query_count'],len(calls))
        self.assertEqual(len(calls),len(set(calls)))
        self.assertGreater(len(calls),0)

    def test_an_intervention_overrides_endogenous_mechanism(self):
        world=m.generate_worlds(55601)[0]
        normal=world.do(roots=2)
        forced=world.do(roots=2,forced={3:1-normal[3]})
        self.assertNotEqual(normal[3],forced[3])
        self.assertEqual(forced[3],1-normal[3])

    def test_surgical_teacher_returns_rule_output_and_validates_context(self):
        world=m.generate_worlds(55601)[0]
        for node in range(3,7):
            for context in range(1<<node):
                self.assertEqual(world.query(node,context),world.equations[node-3].predict(context))
        with self.assertRaises(ValueError):world.query(2,0)
        with self.assertRaises(ValueError):world.query(3,8)

    def test_current_teacher_queries_never_rehearse_old_world(self):
        queried=[];original=m.World.query
        def trace(obj,node,context):
            queried.append((obj.index,node,context))
            return original(obj,node,context)
        with patch.object(m.World,'query',trace):
            r=m.run_chain(55601,'reuse_active')
        self.assertTrue(r['no_old_teacher_rehearsal'])
        self.assertEqual(len(queried),r['total_teacher_queries'])
        # Query numbering for each world is nondecreasing; old worlds are
        # never consulted once the learner moves to a new world.
        self.assertEqual([idx for idx,_,_ in queried],sorted(idx for idx,_,_ in queried))

    def test_reuse_improves_query_count_for_known_dev_pilot(self):
        seed=55601
        fresh=m.run_chain(seed,'fresh_active')
        reuse=m.run_chain(seed,'reuse_active')
        self.assertLess(reuse['total_teacher_queries'],fresh['total_teacher_queries'])
        self.assertEqual(reuse['intervention_correct'],320)
        self.assertEqual(fresh['intervention_correct'],320)
        self.assertEqual(reuse['exact_nodes'],20)
        self.assertEqual(reuse['neural_optimizer_steps'],0)
        self.assertTrue(reuse['unchanged_old_models'])

    def test_falsification_rejects_novel_parity_three_inputs(self):
        for node in range(3,7):
            standard=m.out_of_family_probe(55601,node,0x96,'reuse_active')
            challenge=m.out_of_family_probe(55601,node,0x96,'reuse_falsify')
            self.assertNotEqual(standard['verdict'],'out_of_family')
            self.assertEqual(challenge['verdict'],'out_of_family')
            self.assertGreater(challenge['teacher_query_count'],standard['teacher_query_count'])

    def test_falsifier_is_not_misreported_as_complete_ood_solution(self):
        result=m.out_of_family_probe(55601,3,0xE8,'reuse_falsify')
        self.assertNotEqual(result['verdict'],'out_of_family')
        self.assertFalse(result['exact_equation'])

    def test_disproven_hypothesis_is_cleared_when_all_candidates_eliminated(self):
        # Regression: older inference returned a stale selected equation even
        # while reporting 'out_of_family' after the candidate set went empty.
        base=m.generate_worlds(55601)[0]
        target=3
        pair=(m.Equation((0,),0b10),m.Equation((1,),0b10))
        train,_=m.split_contexts(55601,base.index,target)
        common_zero=next(x for x in train if pair[0].predict(x)==pair[1].predict(x)==0)
        common_one=next(x for x in train if x!=common_zero and pair[0].predict(x)==pair[1].predict(x)==1)
        queries=[common_zero,common_one]
        class ContradictionWorld:
            seed=55601
            index=0
            equations=base.equations
            def query(self,node,context):
                assert node==target
                return 0  # matches first, contradicts both on second
        with patch.object(m,'enumeration',return_value=pair),patch.object(m,'pick_query',side_effect=queries):
            result=m.infer_node(ContradictionWorld(),target,Counter(),'reuse_active')
        self.assertEqual(result['verdict'],'out_of_family')
        self.assertIsNone(result['selected'])
        self.assertEqual(result['confidence'],0.0)
        self.assertFalse(result['exact_equation'])
        self.assertEqual(result['heldout_correct'],0)

    def test_wrong_prior_uses_transformed_counts(self):
        h=m.enumeration(3)
        counts=Counter({8:2})
        good=m.weights_for(h,counts,'reuse_active')
        wrong=m.weights_for(h,counts,'wrong_prior_active')
        self.assertNotEqual(good,wrong)
        self.assertEqual(m.weights_for(h,counts,'fresh_active'),[1.0]*len(h))

    def test_prior_memory_is_sufficient_statistics_not_examples(self):
        r=m.run_chain(55602,'reuse_active')
        self.assertTrue(r['no_old_teacher_rehearsal'])
        self.assertLessEqual(r['final_prior_templates'],16)
        self.assertFalse(any('teacher_transcript' in key for key in r))
        self.assertTrue(all('old_teacher_examples_rehearsed' in s and s['old_teacher_examples_rehearsed']==0 for s in r['stages']))

    def test_injected_forgetting_fails_retention_gate(self):
        clean=[{'old_world_models_unchanged':True,'exact_node_mechanisms':4} for _ in range(5)]
        self.assertTrue(m.retention_audit(clean,require_perfect=True)['joint_pass'])
        corrupted=deepcopy(clean);corrupted[4]['old_world_models_unchanged']=False
        self.assertFalse(m.retention_audit(corrupted,require_perfect=True)['retention_pass'])
        not_mastered=deepcopy(clean);not_mastered[2]['exact_node_mechanisms']=3
        self.assertFalse(m.retention_audit(not_mastered,require_perfect=True)['joint_pass'])
        with self.assertRaises(ValueError):m.retention_audit([])

    def test_passive_control_is_genuine_observational_not_surgical(self):
        observed=[];original=m.World.query
        def fail_if_called(*a,**kw):
            observed.append((a,kw));raise AssertionError('PASSIVE_USED_SURGICAL_TEACHER')
        with patch.object(m.World,'query',fail_if_called):
            r=m.run_passive_observation(55601,episodes=24)
        self.assertEqual(observed,[])
        self.assertEqual(r['total_teacher_queries'],5*24)
        self.assertTrue(r['unchanged_old_models'])

    def test_counterfactual_evaluation_is_deterministic(self):
        world=m.generate_worlds(55601)[0]
        result1=m.intervention_accuracy(world,world.equations)
        result2=m.intervention_accuracy(world,world.equations)
        self.assertEqual(result1,(64,64))
        self.assertEqual(result1,result2)

    def test_retention_matrix_rechecks_all_prior_worlds(self):
        r=m.run_chain(55603,'reuse_active')
        for i,stage in enumerate(r['stages']):
            self.assertEqual(len(stage['retention_matrix']),i+1)
            for j in range(i+1):
                self.assertEqual(stage['retention_matrix'][j]['correct'],
                                 r['stages'][j]['retention_matrix'][j]['correct'])
        self.assertTrue(m.retention_audit(r['stages'])['retention_pass'])
        bad=deepcopy(r['stages']);bad[4]['retention_matrix'][0]['correct']-=1
        self.assertFalse(m.retention_audit(bad)['retention_pass'])

    def test_control_benchmark_barrier_and_ood_reporting(self):
        from scripts.benchmark_causal_world_v36 import run_controls
        with self.assertRaises(ValueError):run_controls((m.SEALED_SEEDS[0],))
        report=run_controls((55601,))
        self.assertEqual(report['phase'],'development_only')
        self.assertEqual(report['passive_summary']['teacher_observation_episodes'],120)
        self.assertEqual(report['out_of_family_summary']['parity3']['6']['falsifier_rejected'],1)
        self.assertEqual(report['out_of_family_summary']['majority3']['3']['falsifier_rejected'],0)

    def test_malformed_world_interventions_refused(self):
        world=m.generate_worlds(55601)[0]
        for forced in ({7:1},{2:2},{-1:0}):
            with self.assertRaises(ValueError):world.do(0,forced)


if __name__=='__main__':unittest.main()
