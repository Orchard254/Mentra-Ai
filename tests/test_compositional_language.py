"""V33 development invariants. Tests never invoke reserved fresh seeds."""
import unittest
from collections import Counter
import torch
from mentra import compositional_language as g
from mentra import role_pointer as p

class TestV33DataAndLearners(unittest.TestCase):
    seed=g.DEV_SEEDS[0]

    def test_active_passive_swap_input_not_semantics(self):
        act=g.Sentence(1,5,2,0,1,0)
        pas=g.Sentence(1,5,2,1,1,0)
        self.assertEqual(act.tokens(0)[2:5],(g.NOUN_BASE+1,g.VERB_BASE+2,g.NOUN_BASE+5))
        self.assertEqual(pas.tokens(0)[2:5],(g.NOUN_BASE+5,g.VERB_BASE+2,g.NOUN_BASE+1))
        for skill in range(5):
            self.assertEqual(act.answer(skill),pas.answer(skill))
        self.assertEqual(act.tokens(0)[-1],g.Q_AGENT)
        self.assertEqual(act.tokens(1)[-1],g.Q_PATIENT)

    def test_semantic_answers_have_five_distinct_types(self):
        x=g.Sentence(3,1,2,0,1,1)
        self.assertEqual([x.answer(i) for i in range(5)],
                         [g.NOUN_BASE+3,g.NOUN_BASE+1,g.VERB_BASE+2,g.NEGATIVE,g.PAST])

    def test_partition_balanced_and_label_blind(self):
        for seed in g.DEV_SEEDS:
            spl=g.split(seed)
            self.assertFalse(spl['depends_on_teacher_labels'])
            a,b,c=[spl[k+'_pairs'] for k in ('train','val','test')]
            self.assertEqual([len(a),len(b),len(c)],[32,8,16])
            self.assertEqual(len(set(a)|set(b)|set(c)),56)
            self.assertFalse(set(a)&set(b) or set(a)&set(c) or set(b)&set(c))
            for grp,count in ((a,4),(b,1),(c,2)):
                self.assertEqual(set(Counter(a for a,b in grp).values()),{count})
                self.assertEqual(set(Counter(b for a,b in grp).values()),{count})

    def test_examples_are_unique_and_stratified(self):
        for part,n,pairs in [('train',256,32),('val',96,8),('test',128,16)]:
            ex=g.generate_examples(self.seed,part,n)
            self.assertEqual(len(set(ex)),n)
            self.assertEqual(set(Counter(v.agent for v in ex).values()),{n//8})
            self.assertEqual(set(Counter(v.patient for v in ex).values()),{n//8})
            self.assertEqual(ex,g.generate_examples(self.seed,part,n))
            self.assertEqual(len(set((v.agent,v.patient) for v in ex)),pairs)

    def test_data_outputs_not_encoded_in_query_token(self):
        examples=g.generate_examples(self.seed,'train',256)
        for task in range(5):
            inputs,targets=g.encode(examples,task)
            self.assertEqual(tuple(inputs.shape),(256,8))
            self.assertTrue(bool((inputs[:,-1]==g.QUERIES[task]).all()))
            self.assertTrue(bool((targets[:,None]==inputs[:,2:7]).sum(-1).eq(1).all()))
            self.assertTrue(bool((inputs[:,0]==g.BOS).all()))

    def test_invalid_sentence_and_seed_rejected(self):
        with self.assertRaises(ValueError):g.Sentence(1,1,0,0,0,0)
        with self.assertRaises(ValueError):g.Sentence(1,2,4,0,0,0)
        with self.assertRaises(ValueError):g.split(999)
        with self.assertRaises(ValueError):g.generate_examples(self.seed,'train',250)
        with self.assertRaises(ValueError):g.generate_examples(self.seed,'train',2000)

    def test_pointer_target_uniquely_identified_by_answer_token(self):
        ex=g.generate_examples(self.seed,'train',256)
        for skill in range(5):
            x,y=g.encode(ex,skill)
            idx=p.pointer_targets(x,y)
            self.assertTrue(bool((x[:,2:7].gather(-1,idx[:,None]).flatten()==y).all()))
            self.assertTrue(bool(((idx>=0)&(idx<5)).all()))

    def test_native_architectures_train_real_transformer(self):
        a=p.NativePointer()
        b=p.RoutedNativePointer()
        c=p.SkillAdapterPointer()
        self.assertIsInstance(a.language_model,g.MentraLM)
        self.assertIsInstance(b.language_model,g.MentraLM)
        self.assertIsInstance(c.language_model,g.MentraLM)
        sample=g.encode(g.generate_examples(self.seed,'train',256)[:8],0)[0]
        self.assertEqual(tuple(a(sample).shape),(8,5))
        self.assertEqual(tuple(b(sample,0).shape),(8,5))
        self.assertEqual(tuple(c(sample,0).shape),(8,5))

    def test_capacity_accounting_and_private_routes(self):
        c=p.SkillAdapterPointer()
        self.assertEqual(sum(x.numel() for x in c.shared_params()),8232)
        self.assertEqual(sum(x.numel() for x in c.private_params(0)),624)
        self.assertEqual(sum(x.numel() for x in c.parameters()),11352)
        self.assertEqual(len(c.adapters),5)
        self.assertEqual(len(c.queries),5)
        r=p.RoutedNativePointer()
        self.assertEqual(len(r.task_queries),5)
        self.assertGreater(r.shared_count(),8232)

    def test_task_mask_does_not_leak_skill_into_native_encoder(self):
        model=p.RoutedNativePointer()
        ex=g.generate_examples(self.seed,'train',256)[:8]
        x0=g.encode(ex,0)[0]
        x1=g.encode(ex,1)[0]
        self.assertTrue(bool((x0[:,:-1]==x1[:,:-1]).all()))
        self.assertFalse(bool((x0[:,-1]==x1[:,-1]).all()))
        # Separate learned queries still produce different logits.
        self.assertFalse(torch.equal(model(x0,0),model(x1,1)))

    def test_no_actual_prior_task_label_replay_with_training(self):
        seed=self.seed
        tr=g.generate_examples(seed,'train',256)
        va=g.generate_examples(seed,'val',96)
        te=g.generate_examples(seed,'test',128)
        x=p.train_adapter(seed,'adapter_shared',tr,va,te,steps=10)
        self.assertEqual(x['steps_total'],50)
        self.assertEqual(x['label_presentations_total'],50*g.BATCH)
        self.assertTrue(all(s['no_prior_labels_replayed'] for s in x['stages']))
        self.assertTrue(x['old_private_route_hashes_stable'])
        self.assertTrue(x['shared_updated_after_first'])

    def test_freezing_is_structural_not_magic_neural_retention(self):
        seed=self.seed
        tr=g.generate_examples(seed,'train',256)
        va=g.generate_examples(seed,'val',96)
        te=g.generate_examples(seed,'test',128)
        x=p.train_adapter(seed,'adapter_frozen',tr,va,te,steps=10)
        self.assertFalse(x['shared_updated_after_first'])
        self.assertTrue(x['old_private_route_hashes_stable'])
        self.assertTrue(all(s['shared_weight_movement']==0 for s in x['stages'][1:]))

    def test_routed_gradient_path_and_query_hashes(self):
        seed=self.seed
        tr=g.generate_examples(seed,'train',256)
        va=g.generate_examples(seed,'val',96)
        te=g.generate_examples(seed,'test',128)
        x=p.train_routed(seed,'routed_naive',tr,va,te,steps=10)
        self.assertEqual(x['total_steps'],50)
        self.assertTrue(x['all_old_queries_unchanged'])
        self.assertTrue(x['shared_updated_every_later_skill'])
        self.assertEqual(x['previous_labeled_examples_replayed'],0)

    def test_evaluation_is_not_used_to_pick_training_gradient(self):
        import inspect
        txt=inspect.getsource(p.train_adapter)
        self.assertIn('loss=F.cross_entropy(model(trainx[ix],skill),y[ix])',txt)
        self.assertNotIn('te[:,',txt)
        self.assertNotIn('test_labels',txt)

    def test_nonuniform_question_mappings_differ_by_voice(self):
        ex=g.generate_examples(self.seed,'train',256)
        active=[e for e in ex if e.voice==0]
        passive=[e for e in ex if e.voice==1]
        self.assertTrue(active and passive)
        for e in active[:5]:
            x,y=g.encode([e],0)
            self.assertEqual(int(p.pointer_targets(x,y)[0]),0)
        for e in passive[:5]:
            x,y=g.encode([e],0)
            self.assertEqual(int(p.pointer_targets(x,y)[0]),2)

if __name__=='__main__':unittest.main()
