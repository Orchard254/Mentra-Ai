"""CPU concept reuse tests; no gradients, neural training or raw-example memory."""
import copy
import json
import unittest
from itertools import product

from mentra.concept_composition import EvolvingConcept, StreamingConceptComposer
from mentra.concept_reuse import FrozenSource, ConceptReuseLearner
from mentra.concept_reuse_study import (
    DEVELOPMENT_SEEDS, FEATURES, SOURCE_TASKS, TARGET_TASKS,
    run_seed, split, teach_sources,
)


class ConceptReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pretrain, cls.target1, cls.target2, cls.holdout = split(DEVELOPMENT_SEEDS[0])
        cls.sources = teach_sources(cls.pretrain)

    def test_source_concepts_learned_before_target_data_and_are_frozen(self):
        self.assertEqual(len(self.sources), 3)
        self.assertEqual({s.name for s in self.sources}, {name for name, _ in SOURCE_TASKS})
        for source, (_, teacher) in zip(self.sources, SOURCE_TASKS):
            self.assertEqual(sum(source.predict(x) == teacher(x)
                                 for x in self.target1+self.target2+self.holdout), 176)
            source.verify_unchanged()
            self.assertEqual(len(source.fingerprint), 64)
            self.assertEqual(source.state()['composition']['observations'], 80)
            self.assertNotIn('raw_examples', source.state())

    def test_target_teacher_partitions_are_disjoint_and_complete(self):
        all_rows = self.pretrain+self.target1+self.target2+self.holdout
        self.assertEqual(len(all_rows), 256)
        self.assertEqual(len(set(all_rows)), 256)
        self.assertEqual([len(part) for part in
                         (self.pretrain,self.target1,self.target2,self.holdout)],
                         [80,48,48,80])

    def test_automatic_prior_selection_learns_two_compositions(self):
        for (name, target), training in zip(TARGET_TASKS,(self.target1,self.target2)):
            with self.subTest(name=name):
                learner=ConceptReuseLearner(name,self.sources)
                for x in training[:24]:
                    learner.observe(x,target(x))
                expression=learner.define()
                self.assertEqual(expression['status'],'SUPPORTED_REUSE_HYPOTHESIS')
                self.assertEqual(expression['source_concept'],SOURCE_TASKS[0][0])
                self.assertEqual(expression['source_sha256'],self.sources[0].fingerprint)
                self.assertEqual(sum(learner.predict(x)==target(x) for x in self.holdout),80)
                self.assertEqual(learner.state_summary()['target_candidate_count'],24)
                self.assertEqual(learner.state_summary()['stored_raw_examples'],0)

    def test_unrelated_sources_cannot_replace_useful_source(self):
        name, teacher = TARGET_TASKS[0]
        learner=ConceptReuseLearner(name,self.sources[1:])
        for x in self.target1:
            learner.observe(x, teacher(x))
        self.assertNotEqual(learner.define()['status'],'SUPPORTED_REUSE_HYPOTHESIS')
        self.assertTrue(all(learner.predict(x) is None for x in self.holdout))

    def test_scratch_rule_does_not_gain_unfair_unseen_example_access(self):
        name, teacher=TARGET_TASKS[1]
        baseline=StreamingConceptComposer(name,FEATURES,max_arity=4,min_observations=16)
        for x in self.target2[:32]:
            baseline.observe(x,teacher(x))
        self.assertIsNone(baseline.candidate())
        self.assertTrue(all(baseline.predict(x) is None for x in self.holdout))

    def test_missing_support_never_generates_certain_definition(self):
        learner=ConceptReuseLearner('new_idea',self.sources)
        self.assertEqual(learner.define()['status'],
                         'INSUFFICIENT_OR_CONFLICTING_REUSE_EVIDENCE')
        self.assertIsNone(learner.predict(self.holdout[0]))
        for x in self.target1[:8]:
            learner.observe(x,TARGET_TASKS[0][1](x))
        self.assertIsNone(learner.predict(self.holdout[0]))

    def test_target_state_roundtrip_and_untouched_source_fingerprints(self):
        learner=ConceptReuseLearner('new_idea',self.sources)
        versions=[s.fingerprint for s in self.sources]
        for x in self.target1:
            learner.observe(x,TARGET_TASKS[0][1](x))
        saved=learner.export_state()
        restored=ConceptReuseLearner.from_state(json.loads(json.dumps(saved)))
        self.assertEqual(restored.define(),learner.define())
        self.assertEqual([restored.predict(x) for x in self.holdout],
                         [learner.predict(x) for x in self.holdout])
        self.assertEqual(versions,[s.fingerprint for s in self.sources])
        self.assertEqual(saved['observations'],48)
        self.assertNotIn('examples',saved)
        self.assertNotIn('raw_examples',saved)
        self.assertEqual(learner.state_summary()['stored_raw_examples'],0)

    def test_label_input_and_source_guards_atomic(self):
        learner=ConceptReuseLearner('new_idea',self.sources)
        before=learner.export_state()
        with self.assertRaises(TypeError):
            learner.observe(self.target1[0],1)
        with self.assertRaises(ValueError):
            learner.observe((False, True),True)
        self.assertEqual(learner.export_state(),before)
        with self.assertRaises(RuntimeError):
            learner.correct(self.target1[0],old_outcome=True,new_outcome=False)
        self.assertEqual(learner.export_state(),before)
        with self.assertRaises(ValueError):
            ConceptReuseLearner('concept_parity_abc',self.sources)
        with self.assertRaises(ValueError):
            ConceptReuseLearner('new_idea',(self.sources[0],self.sources[0]))

    def test_tampering_source_is_detected_even_with_cached_definition(self):
        learner=ConceptReuseLearner('new_idea',tuple(
            FrozenSource(EvolvingConcept.from_belief(source.state()))
            for source in self.sources))
        for x in self.target1[:24]:
            learner.observe(x,TARGET_TASKS[0][1](x))
        self.assertEqual(learner.define()['status'],'SUPPORTED_REUSE_HYPOTHESIS')
        source=learner.sources[0]
        source._source.observe(self.target1[24],True)  # Simulate unauthorized mutation
        with self.assertRaisesRegex(RuntimeError,'SOURCE_CONCEPT_WAS_MUTATED'):
            learner.define()
        old=learner.observations
        with self.assertRaisesRegex(RuntimeError,'SOURCE_CONCEPT_WAS_MUTATED'):
            learner.observe(self.target1[25],True)
        self.assertEqual(learner.observations,old)

    def test_snapshot_rejects_forged_or_truncated_contents(self):
        learner=ConceptReuseLearner('new_idea',self.sources)
        for x in self.target1[:24]:
            learner.observe(x,TARGET_TASKS[0][1](x))
        original=learner.export_state()
        for kind in ('fake_hash','missing_candidate','duplicate_candidate',
                     'wrong_count','bad_source','corrupted_marginal'):
            wrong=copy.deepcopy(original)
            if kind=='fake_hash': wrong['sources'][0]['sha256']='0'*64
            if kind=='missing_candidate': wrong['candidates'].pop()
            if kind=='duplicate_candidate':wrong['candidates'][1]=wrong['candidates'][0]
            if kind=='wrong_count':wrong['observations']+=1
            if kind=='bad_source':wrong['sources'].pop(0)
            if kind=='corrupted_marginal':wrong['candidates'][0]['state']['marginals'][0][0][0]=-9
            with self.subTest(kind=kind):
                with self.assertRaises((ValueError, KeyError)):
                    ConceptReuseLearner.from_state(wrong)

    def test_target_memory_size_does_not_grow_with_48_experiences(self):
        learner=ConceptReuseLearner('new_idea',self.sources)
        before=learner.state_summary()['target_scalar_count_slots']
        self.assertEqual(before,24*18)
        for x in self.target1:
            learner.observe(x,TARGET_TASKS[0][1](x))
        self.assertEqual(learner.state_summary()['target_scalar_count_slots'],before)
        self.assertEqual(learner.state_summary()['stored_raw_examples'],0)

    def test_two_target_development_runs_retain_prior_knowledge(self):
        for seed in DEVELOPMENT_SEEDS[:2]:
            with self.subTest(seed=seed):
                report=run_seed(seed)
                self.assertTrue(report['no_prior_target_rows_replayed'])
                self.assertTrue(report['old_source_retained_exact_snapshot'])
                self.assertTrue(report['earlier_target_remained_unmodified_after_next_target'])
                self.assertEqual(len(report['target_tasks']),2)
                self.assertEqual(report['label_exposures']['three_sources_plus_two_targets'],336)
                for record in report['target_tasks']:
                    self.assertEqual(record['fixed_checkpoints'][-1]['scores']['reuse']['correct'],80)
                    self.assertEqual(record['first_full_heldout_checkpoint']['wrong_source'],None)


if __name__=='__main__':
    unittest.main()
