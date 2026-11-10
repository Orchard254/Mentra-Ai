"""V39 focused tests; they do not run reserved five fresh seeds."""
import itertools
import unittest
import torch
from mentra.native_relational_chain import (
    DEV_SEEDS, FRESH_SEEDS, TASKS, FAMILIES, ARMS, CFG,
    Sentence, partition, examples, tensors, RoutedMentra,
    learn, digest, run_seed
)


class NativeRelationalChainTests(unittest.TestCase):
    def test_registered_sets_and_families(self):
        self.assertEqual(len(TASKS), 6)
        self.assertEqual(len(FAMILIES), len(TASKS))
        self.assertEqual(len(DEV_SEEDS),3)
        self.assertEqual(len(FRESH_SEEDS),5)
        self.assertFalse(set(DEV_SEEDS) & set(FRESH_SEEDS))
        self.assertEqual(set(FAMILIES), {'role','conditional','compositional'})
        self.assertEqual(len(ARMS),3)

    def test_teacher_validation(self):
        with self.assertRaises(ValueError): Sentence(0,0,0,0,0,0)
        with self.assertRaises(ValueError): Sentence(0,1,4,0,0,0)
        with self.assertRaises(ValueError): Sentence(0,1,2,3,0,0)
        with self.assertRaises(ValueError): Sentence(0,1,2,0,0,0).pointer(6)

    def test_feature_vectors_require_multiple_properties(self):
        # A change to an unrelated nuisance property must not alter the label.
        for task in range(6):
            for verb, voice, negative, past in itertools.product(range(4),range(2),range(2),range(2)):
                a=Sentence(0,1,verb,voice,negative,past)
                b=Sentence(2,3,verb,voice,negative,past)
                self.assertEqual(a.pointer(task),b.pointer(task))

    def test_conditional_xor_not_single_feature(self):
        # No one voice/verb/negation/tense feature uniquely predicts XOR outputs.
        rows=[Sentence(0,1,v,w,n,p) for v,w,n,p in itertools.product(range(4),range(2),range(2),range(2))]
        for task in (4,5):
            for key in ('verb','voice','negative','past'):
                for value in sorted({getattr(s,key) for s in rows}):
                    labels={s.pointer(task) for s in rows if getattr(s,key)==value}
                    self.assertEqual(labels,{0,2},(task,key,value))

    def test_all_splits_are_pair_disjoint(self):
        for seed in DEV_SEEDS:
            groups={p:examples(seed,p) for p in ('train','val','test')}
            self.assertEqual([len(groups[p]) for p in groups],[256,96,128])
            pairs=[{(x.agent,x.patient) for x in groups[p]} for p in groups]
            self.assertEqual([len(p) for p in pairs],[32,8,16])
            self.assertFalse(pairs[0]&pairs[1])
            self.assertFalse(pairs[0]&pairs[2])
            self.assertFalse(pairs[1]&pairs[2])

    def test_both_labels_represented_each_task_each_split(self):
        for task in range(6):
            for split in ('train','val','test'):
                x,y=tensors(examples(DEV_SEEDS[0],split),task)
                self.assertEqual(len(x),len(y))
                self.assertEqual(set(y.tolist()),{0,2})

    def test_grammar_is_shared_between_skills(self):
        rows=examples(DEV_SEEDS[0],'train')
        a=tensors(rows,0)[0]
        for task in range(1,6):
            self.assertTrue(torch.equal(a,tensors(rows,task)[0]))
        self.assertTrue(any(not torch.equal(tensors(rows,0)[1],tensors(rows,k)[1]) for k in range(1,6)))

    def test_query_marker_mask_prevents_shortcut(self):
        seed=DEV_SEEDS[0]
        model=RoutedMentra(seed);model.add_route(seed,0)
        x=tensors(examples(seed,'test'),0)[0][:4]
        z=x.clone();z[:,-1]=31
        with torch.no_grad(): self.assertTrue(torch.equal(model(x,0),model(z,0)))

    def test_route_dimensions(self):
        seed=DEV_SEEDS[0]
        model=RoutedMentra(seed)
        r=model.add_route(seed,0)
        self.assertEqual(sum(p.numel() for p in model.route_params(r)),624)
        x=tensors(examples(seed,'train'),0)[0][:2]
        self.assertEqual(model(x,r).shape,(2,5))
        self.assertEqual(CFG.vocab_size,32)

    def test_invalid_training_controls(self):
        with self.assertRaises(ValueError):run_seed(FRESH_SEEDS[0],steps=0)
        with self.assertRaises(ValueError):run_seed(0,steps=1)
        with self.assertRaises(ValueError):partition(0)
        with self.assertRaises(ValueError):examples(DEV_SEEDS[0],'future')

    def test_short_cpu_arms_and_old_route_invariance(self):
        r=run_seed(DEV_SEEDS[0],steps=8)
        self.assertEqual(set(r['arms']),set(ARMS))
        for arm,record in r['arms'].items():
            self.assertEqual(len(record['stages']),6)
            for stage in record['stages']:
                self.assertEqual(stage['old_labeled_examples_used_in_later_gradients'],0)
                self.assertEqual(stage['unique_current_train_examples'],256)
            if arm=='frozen_routes':
                self.assertTrue(record['source_native_frozen'])
                self.assertEqual(record['forgotten_old_correct'],0)
                self.assertTrue(record['source_route_unchanged'])
            if arm=='plastic_no_replay':
                self.assertTrue(record['source_route_unchanged'])
            if arm=='scratch_independent':
                self.assertIsNone(record['final_retained_correct_by_stage'])

    def test_teacher_is_stable_across_label_generation(self):
        rows=examples(DEV_SEEDS[0],'val')
        for task in range(6):
            x,y=tensors(rows,task)
            self.assertEqual(y.tolist(),[s.pointer(task) for s in rows])

if __name__=='__main__':unittest.main()
