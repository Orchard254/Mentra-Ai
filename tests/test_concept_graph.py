"""Small CPU-only tests for learned multi-concept and recursive reuse.

Teacher knowledge occurs only in this study/test layer; the graph model
receives feature vectors and one outcome at a time, no teacher rule formulas.
"""
from __future__ import annotations

from copy import deepcopy
import unittest

from mentra.concept_graph import ConceptGraph, FrozenDerived
from mentra.concept_graph_chain_study import (
    FEATURES, CHECKPOINTS, DEV_SEEDS, CONFIRMATION_SEEDS,
    split, learn_sources, teacher_tasks, feature_permutation, run_seed, check)
from mentra.concept_composition import StreamingConceptComposer


class MultiConceptGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src, cls.streams, cls.heldout = split(DEV_SEEDS[0])
        cls.priors = learn_sources(cls.src,DEV_SEEDS[0])
        cls.teachers = teacher_tasks(DEV_SEEDS[0])
        cls.first = ConceptGraph('graph_first', cls.priors)
        for x in cls.streams[0]:
            cls.first.observe(x, bool(cls.teachers[0][1](x)))
        cls.frozen = FrozenDerived(cls.first)

    def test_first_concept_selects_two_prior_concepts_not_just_raw(self):
        self.assertEqual(self.first.define()['status'], 'SUPPORTED_COMPOSITE')
        self.assertEqual(self.first.define()['inputs'],
                         ['concept:parity_abc','concept:parity_efg'])
        self.assertEqual(check(self.first,self.heldout,self.teachers[0][1])['correct'],56)
        self.assertEqual(self.first.summary()['candidate_pairs'],55)
        self.assertEqual(self.first.summary()['stored_example_rows'],0)

    def test_two_hop_chain_selects_derived_concept_and_property(self):
        second=ConceptGraph('graph_second',self.priors+(self.frozen,))
        for x in self.streams[1]:second.observe(x,bool(self.teachers[1][1](x)))
        self.assertEqual(second.define()['status'],'SUPPORTED_COMPOSITE')
        self.assertIn('concept:graph_first',second.define()['inputs'])
        self.assertIn('feature:'+str(feature_permutation(DEV_SEEDS[0])[3]),second.define()['inputs'])
        self.assertTrue(check(second,self.heldout,self.teachers[1][1])['mastered'])

    def test_three_hop_chain_uses_latest_concept_and_another_prior(self):
        # Full three-stage development protocol and all controls; no model import
        # of teacher formulas is needed.
        r=run_seed(DEV_SEEDS[1])
        self.assertEqual(r['status'],'COMPLETE_3_TARGET_CHAIN')
        self.assertEqual(len(r['targets']),3)
        self.assertEqual(r['all_source_and_target_labels'],360)
        self.assertEqual(r['targets'][2]['source_nodes_selected'],
                         ['concept:parity_beh','concept:use_learned_source_and_feature'])
        self.assertTrue(r['earlier_concepts_frozen_unchanged'])
        for stage in r['targets']:
            self.assertEqual(stage['first_mastery_checkpoint']['ablation'],None)
            self.assertEqual(stage['first_mastery_checkpoint']['raw_scratch'],None)
            self.assertIsNotNone(stage['first_mastery_checkpoint']['reuse'])

    def test_raw_and_missing_source_controls_cannot_claim_mastery(self):
        target=self.teachers[0][1]
        missing=ConceptGraph('missing_source',(self.priors[0],self.priors[2]))
        raw=StreamingConceptComposer('only_raw',FEATURES,max_arity=4,
                                     min_context_support=2,min_observations=24)
        for x in self.streams[0]:
            y=bool(target(x));missing.observe(x,y);raw.observe(x,y)
        self.assertFalse(check(missing,self.heldout,target)['mastered'])
        self.assertFalse(check(raw,self.heldout,target)['mastered'])

    def test_frozen_snapshot_does_not_follow_later_model_updates(self):
        before=self.frozen.fingerprint
        outputs=tuple(self.frozen.predict(x) for x in self.heldout)
        model=ConceptGraph('copy',self.priors)
        for x in self.streams[0]:model.observe(x,bool(self.teachers[0][1](x)))
        frozen=FrozenDerived(model)
        model.observe(self.heldout[0],bool(self.teachers[0][1](self.heldout[0])))
        self.assertNotEqual(model.observations,frozen.state()['observations'])
        self.assertEqual(before,self.frozen.fingerprint)
        self.assertEqual(outputs,tuple(self.frozen.predict(x) for x in self.heldout))
        frozen.verify_unchanged()

    def test_integrity_and_state_roundtrip_with_nested_sources(self):
        second=ConceptGraph('saved_second',self.priors+(self.frozen,))
        for x in self.streams[1]:second.observe(x,bool(self.teachers[1][1](x)))
        payload=second.export_state()
        self.assertEqual(set(payload),{'format','name','sources','observations','candidate_states'})
        restored=ConceptGraph.from_state(payload)
        self.assertEqual(restored.define(),second.define())
        self.assertEqual(tuple(restored.predict(x) for x in self.heldout),
                         tuple(second.predict(x) for x in self.heldout))
        tampered=deepcopy(payload)
        tampered['sources'][-1]['fingerprint']='0'*64
        with self.assertRaises(ValueError):ConceptGraph.from_state(tampered)

    def test_rejects_bad_input_and_unproven_corrections(self):
        g=ConceptGraph('testing_graph',self.priors)
        with self.assertRaises(TypeError):g.observe(tuple([True]*8),1)
        with self.assertRaises(ValueError):g.observe((True,False),True)
        with self.assertRaises(RuntimeError):g.correct(self.heldout[0],old=True,new=False)
        with self.assertRaises(ValueError):ConceptGraph('bad',self.priors,min_examples=1)
        with self.assertRaises(ValueError):ConceptGraph(self.priors[0].name,self.priors)

    def test_rejects_mutated_priors_at_observe_boundary_without_partial_update(self):
        snap=deepcopy(self.frozen._snapshot)
        corrupt=FrozenDerived(self.first)
        bad=ConceptGraph('guard_against_mutation',self.priors+(corrupt,))
        corrupt._snapshot['observations']+=1
        with self.assertRaises(RuntimeError):bad.observe(self.streams[1][0],True)
        self.assertEqual(bad.observations,0)
        self.assertEqual(snap['observations'],self.frozen.state()['observations'])

    def test_out_of_hypothesis_three_source_relation_abstains(self):
        # This teacher rule needs three learned source outputs together;
        # the learner may combine only two nodes in this research version.
        learner=ConceptGraph('unsupported_three_way_source_xor',self.priors)
        truth=lambda x: self.priors[0].predict(x) ^ self.priors[1].predict(x) ^ self.priors[2].predict(x)
        for x in self.streams[0]:learner.observe(x,bool(truth(x)))
        self.assertEqual(learner.define()['status'],'NO_SUPPORTED_TWO_NODE_RELATION')
        result=check(learner,self.heldout,truth)
        self.assertEqual(result['covered'],0)
        self.assertFalse(result['mastered'])

    def test_source_holdout_disjoint_and_known_seed_protocol(self):
        for seed in DEV_SEEDS+CONFIRMATION_SEEDS:
            source,target,heldout=split(seed)
            self.assertEqual([len(source),*(len(x) for x in target),len(heldout)],
                             [80,40,40,40,56])
            self.assertEqual(len(set(source+target[0]+target[1]+target[2]+heldout)),256)
        with self.assertRaises(ValueError):split(999)
        self.assertEqual(CHECKPOINTS,(24,32,40))
        perms=[feature_permutation(seed) for seed in DEV_SEEDS+CONFIRMATION_SEEDS]
        self.assertTrue(all(sorted(p)==list(range(8)) for p in perms))
        self.assertGreater(len(set(perms)),1)


if __name__=='__main__':unittest.main()
