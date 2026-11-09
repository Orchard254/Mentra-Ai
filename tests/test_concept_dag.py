"""CPU-only regression tests for deduplicated concept knowledge graphs.

No source examples are copied to target training or the saved concept DAG.
"""
import unittest
from copy import deepcopy
import json

from mentra.concept_dag import ConceptRegistry,DAGConceptLearner,_digest
from mentra.concept_dag_study import run, split, tasks, DEVELOPMENT_SEEDS
from mentra.concept_composition import EvolvingConcept


class CompactKnowledgeGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=8051
        cls.split=split(cls.seed)
        cls.source,cls.targets=tasks(cls.seed)
        cls.store=ConceptRegistry(tuple('abcdefgh'))
        for name,fn in cls.source:
            model=EvolvingConcept(name,tuple('abcdefgh'))
            for x in cls.split[0]:model.observe(x,bool(fn(x)))
            cls.store.add_source(model)
        cls.starting_hashes={name:cls.store.sha(name) for name in cls.store.names()}
        cls.saved_states=[]
        for (name,fn),rows in zip(cls.targets,cls.split[1:4]):
            learner=DAGConceptLearner(name,cls.store)
            for x in rows:learner.observe(x,bool(fn(x)))
            if learner.define()['status']!='SUPPORTED_RELATION':
                raise AssertionError('DEVELOPMENT_CHAIN_NOT_SUPPORTED')
            cls.store.add_composite(learner)
            cls.saved_states.append(cls.store.export_snapshot())

    def test_chained_three_concepts_generalize_without_replay(self):
        test=self.split[-1]
        self.assertEqual([len(s) for s in self.split],[80,40,40,40,56])
        self.assertEqual(len(set(sum((list(x) for x in self.split),[]))),256)
        for name,fn in self.targets:
            self.assertEqual(sum(self.store.predict(name,x)==bool(fn(x)) for x in test),56)
        self.assertEqual(self.store.names(),('source_one','source_two','source_three',
                                            'concept_first','concept_second','concept_third'))

    def test_saved_graph_contains_one_node_per_concept_not_copied_ancestry(self):
        state=self.store.export_snapshot()
        self.assertEqual(len(state['nodes']),6)
        self.assertEqual(len(set(x['data']['name'] for x in state['nodes'])),6)
        self.assertTrue(all(x['data'].get('references') is not None for x in state['nodes']))
        self.assertEqual(self.store.summary()['stored_raw_example_rows'],0)
        self.assertTrue(self.store.summary()['source_ancestry_deduplicated'])
        self.assertEqual(self.store.summary()['source_count'],3)
        self.assertEqual(self.store.summary()['composite_count'],3)
        # Derived nodes contain formula references, never recursive source beliefs.
        for entry in state['nodes'][3:]:
            self.assertNotIn('belief',entry['data'])
            self.assertEqual(len(entry['data']['operator']),4)
            self.assertTrue(all(type(z) is bool for z in entry['data']['operator']))

    def test_snapshot_restores_same_predicted_meaning_and_fingerprints(self):
        other=ConceptRegistry.from_snapshot(self.store.export_snapshot())
        self.assertEqual(other.export_snapshot(),self.store.export_snapshot())
        for name in self.store.names():
            self.assertEqual(other.sha(name),self.store.sha(name))
            self.assertEqual(tuple(other.predict(name,x) for x in self.split[-1]),
                             tuple(self.store.predict(name,x) for x in self.split[-1]))

    def test_hash_tampering_and_missing_dependencies_fail_closed(self):
        state=deepcopy(self.store.export_snapshot())
        state['nodes'][-1]['data']['operator'][0] ^= True
        with self.assertRaises(ValueError):ConceptRegistry.from_snapshot(state)
        data=state['nodes'][-1]['data']
        state['nodes'][-1]['sha256']=_digest(data)
        with self.assertRaisesRegex(ValueError,'SEMANTIC_OPERATOR_NOT_SUPPORTED'):
            ConceptRegistry.from_snapshot(state)
        other=deepcopy(self.store.export_snapshot())
        other['nodes'].pop(-2)
        with self.assertRaises(ValueError):ConceptRegistry.from_snapshot(other)

    def test_retention_of_existing_source_hashes_after_new_learning(self):
        for name,h in self.starting_hashes.items():
            self.assertEqual(self.store.sha(name),h)
        for snapshot in self.saved_states:
            for name,h in self.starting_hashes.items():
                self.assertEqual(next(e for e in snapshot['nodes'] if e['data']['name']==name)['sha256'],h)

    def test_bad_teacher_data_or_untracked_corrections_rejected(self):
        model=DAGConceptLearner('next_concept',self.store)
        with self.assertRaises(TypeError):model.observe(tuple([True]*8),1)
        with self.assertRaises(ValueError):model.observe((True,False),True)
        with self.assertRaises(RuntimeError):model.correct(None,True)
        with self.assertRaises(ValueError):DAGConceptLearner('concept_first',self.store)

    def test_prior_learning_makes_three_source_relation_expressible(self):
        model=DAGConceptLearner('now_composable_triple_source_xor',self.store)
        source_names=self.store.names()[:3]
        truth=lambda x: self.store.predict(source_names[0],x) ^ self.store.predict(source_names[1],x) ^ self.store.predict(source_names[2],x)
        for x in self.split[1]:model.observe(x,bool(truth(x)))
        # Because the prior graph now also has derived target1=source1 XOR source2,
        # the 3-way relation CAN be expressed as derived target1 XOR source3.
        self.assertEqual(model.define()['status'],'SUPPORTED_RELATION')
        self.assertEqual(sum(model.predict(x)==bool(truth(x)) for x in self.split[-1]),56)

    def test_storage_comparison_against_recursive_nested_legacy_snapshots(self):
        r=run(8052)
        self.assertEqual(r['status'],'THREE_HOP_DAG_COMPLETE')
        self.assertEqual(r['cumulative_labels'],360)
        self.assertLess(r['registry_to_legacy_byte_ratio'],0.35)
        self.assertGreater(r['recursive_legacy_derived_snapshot_sum_bytes'],r['registry_snapshot_json_bytes'])
        self.assertTrue(all(t['checkpoints'][-1]['reuse']['mastered'] for t in r['targets']))
        self.assertTrue(all(not t['checkpoints'][-1]['ablation']['mastered'] for t in r['targets']))
        self.assertTrue(all(not t['checkpoints'][-1]['scratch']['mastered'] for t in r['targets']))


if __name__=='__main__':unittest.main()
