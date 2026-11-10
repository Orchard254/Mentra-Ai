"""V36 scoped, fast, teacher-blind version-space / certificate tests.

No fresh reserved neural seed training occurs in this unit suite.
"""
import math
import unittest
import torch
from mentra.stratified_skill_reuse import (
    ALL_FORMS, DEV_SEEDS, FRESH_SEEDS, ARMS, SPLITS, dataset, partition,
    gram, verify_grammar, verify_certified, certificate_sample_size,
    _schedule,
)
from mentra.selective_skill_reuse import encode_stage
from mentra.compositional_language import TRAIN_SENTENCES, VAL_SENTENCES, TEST_SENTENCES

class ConstantPointer:
    def __init__(self):self.adapters=[object()]
    def eval(self):return self
    def __call__(self,x,route):
        assert route==0
        result=torch.zeros((len(x),5),dtype=torch.float32)
        result[:,0]=3.0
        return result

class StratifiedSkillReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=DEV_SEEDS[0]
        cls.model=ConstantPointer()
        cls.train=dataset(cls.seed,'train',TRAIN_SENTENCES)
        cls.val=dataset(cls.seed,'val',VAL_SENTENCES)
        cls.tx,_,_=encode_stage(cls.train,0)
        cls.vx,_,_=encode_stage(cls.val,0)

    def test_no_seed_leak_and_registered_sets(self):
        self.assertFalse(set(DEV_SEEDS)&set(FRESH_SEEDS))
        self.assertEqual((len(DEV_SEEDS),len(FRESH_SEEDS)),(3,5))
        self.assertEqual(len(ARMS),7)
        with self.assertRaises(ValueError):partition(56601)

    def test_all_32_grammar_cells_present_and_split_disjoint(self):
        self.assertEqual(len(ALL_FORMS),32)
        p=partition(self.seed)
        self.assertFalse(p['depends_on_teacher'])
        self.assertEqual(tuple(map(len,(p['train'],p['val'],p['test']))),(32,8,16))
        self.assertEqual(len(set(p['train']+p['val']+p['test'])),56)
        self.assertEqual({gram(x) for x in self.tx},set(ALL_FORMS))
        self.assertGreaterEqual(len({gram(x) for x in self.vx}),30)

    def test_queries_cover_all_32_forms_at_32_labels(self):
        for seed in DEV_SEEDS:
            train=dataset(seed,'train',TRAIN_SENTENCES)
            val=dataset(seed,'val',VAL_SENTENCES)
            tx,_,_=encode_stage(train,0);vx,_,_=encode_stage(val,0)
            trace=[]
            def teacher(split,i):trace.append((split,i));return 0
            result=verify_grammar(self.model,tx,vx,teacher,seed=seed,stage=5,mode='stratified32')
            self.assertEqual(result['route'],0)
            self.assertEqual(result['grammar_cells'],32)
            self.assertEqual(result['total_labels'],32)
            self.assertEqual(len({(a['part'],a['index']) for a in result['asked']}),32)
            self.assertEqual(trace,[(a['part'],a['index']) for a in result['asked']])
            self.assertEqual(sum(a['part']=='train' for a in result['asked']),24)
            self.assertEqual(sum(a['part']=='val' for a in result['asked']),8)

    def test_64_queries_still_cover_all_32_without_duplicates(self):
        q=verify_grammar(self.model,self.tx,self.vx,lambda p,i:0,
                         seed=self.seed,stage=5,mode='stratified64')
        self.assertEqual((q['route'],q['total_labels'],q['grammar_cells']),(0,64,32))
        self.assertEqual(len({(a['part'],a['index']) for a in q['asked']}),64)

    def test_grammar_rule_one_changed_cell_detected(self):
        witness={(x['part'],x['index']):gram((self.tx if x['part']=='train' else self.vx)[x['index']])
                 for x in verify_grammar(self.model,self.tx,self.vx,lambda p,i:0,seed=self.seed,stage=5,mode='stratified32')['asked']}
        # Teacher is fixed function of x, not selected via observed outputs.
        for target_form in ((1,2,1,1),(0,0,0,0),(1,3,1,1)):
            def teacher(part,i):
                return 2 if gram((self.tx if part=='train' else self.vx)[i])==target_form else 0
            r=verify_grammar(self.model,self.tx,self.vx,teacher,seed=self.seed,stage=5,mode='stratified32')
            self.assertIsNone(r['route'])
            self.assertTrue(any(v==target_form for v in witness.values()))

    def test_same_labels_can_still_hide_noun_exception(self):
        # A new teacher can disagree exclusively on some input never queried.
        base=verify_grammar(self.model,self.tx,self.vx,lambda p,i:0,seed=self.seed,stage=5,mode='stratified32')
        checked={(v['part'],v['index']) for v in base['asked']}
        miss=next(i for i in range(len(self.tx)) if ('train',i) not in checked)
        self.assertIsNotNone(miss)
        self.assertEqual(base['route'],0)
        # That counterexample is not a feature available to the router.

    def test_finite_population_formula(self):
        self.assertEqual(certificate_sample_size(232,11),65)
        self.assertEqual(certificate_sample_size(88,4),53)
        for n,d in ((232,11),(88,4)):
            k=certificate_sample_size(n,d)
            p=lambda j: math.comb(n-d,j)/math.comb(n,j) if j<=n-d else 0
            self.assertLessEqual(p(k),0.025)
            self.assertGreater(p(k-1),0.025)

    def test_certificate_exact_budget_and_no_duplicate_labels(self):
        asked=[]
        def oracle(part,i):asked.append((part,i));return 0
        r=verify_certified(self.model,self.tx,self.vx,oracle,seed=self.seed,stage=5)
        self.assertTrue(r['certificate'])
        self.assertEqual(r['route'],0)
        self.assertEqual(r['total_labels'],150)
        self.assertEqual(r['grammar_cells'],32)
        self.assertEqual(len(asked),150)
        self.assertEqual(len(set(asked)),150)
        self.assertEqual(asked,[(z['part'],z['index']) for z in r['asked']])
        self.assertEqual(r['sample_bound']['train_extra'],65)
        self.assertEqual(r['sample_bound']['validation_extra'],53)
        self.assertEqual(r['future_preview'],0)
        self.assertEqual(r['old_label_replay'],0)

    def test_certificate_can_refuse_imperfect_same_grammar(self):
        original=verify_certified(self.model,self.tx,self.vx,lambda p,i:0,seed=self.seed,stage=5)
        # Fix hidden teacher to differ in the first independently sampled
        # certification coordinate, so grammar probe remains fully matching.
        independent=original['asked'][32]
        mismatch=(independent['part'],independent['index'])
        seen=[]
        def teacher(part,i):
            seen.append((part,i))
            return 2 if (part,i)==mismatch else 0
        rejected=verify_certified(self.model,self.tx,self.vx,teacher,seed=self.seed,stage=5)
        self.assertIsNone(rejected['route'])
        self.assertFalse(rejected['certificate'])
        self.assertEqual(len(seen),33)
        self.assertEqual(rejected['total_labels'],33)

    def test_input_validation(self):
        with self.assertRaises(ValueError):certificate_sample_size(0,3)
        with self.assertRaises(ValueError):certificate_sample_size(20,21)
        with self.assertRaises(ValueError):certificate_sample_size(20,1,1.0)
        with self.assertRaises(ValueError):verify_grammar(self.model,self.tx,self.vx,lambda p,i:0,seed=self.seed,stage=0,mode='stratified32')
        with self.assertRaises(ValueError):verify_grammar(self.model,self.tx,self.vx,lambda p,i:0,seed=self.seed,stage=1,mode='other')

if __name__=='__main__':unittest.main()
