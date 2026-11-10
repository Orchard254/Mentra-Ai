"""Development-only checks; reserve V35 fresh seeds for prospective scoring."""
import math
import unittest
import torch
from mentra.active_skill_reuse import (
    DEV_SEEDS,FRESH_SEEDS,ARMS,BUDGETS,partition,sentences,query_current,
    run_seed,rare_miss_probe,study,
)
from mentra.selective_skill_reuse import GrowingPointer,encode_stage,TASKS,MEANINGS,REUSE_MIN_FRAC
from mentra.compositional_language import TRAIN_SENTENCES,VAL_SENTENCES,TEST_SENTENCES,Sentence


class FakeRoutes:
    """Frozen teacher-agnostic candidate predictions for query-control tests."""
    def __init__(self):self.adapters=[object(),object()]
    def eval(self):return self
    def __call__(self,x,route):
        y=torch.zeros((len(x),5),dtype=torch.float32)
        # route0 always copies first noun; route1 selects differently by voice.
        pos=0 if route==0 else None
        if pos is not None:y[:,pos]=2
        else:
            p=torch.where(x[:,1]==2,0,2)
            y.scatter_(1,p[:,None],2)
        return y


class ActiveReuseUnitTests(unittest.TestCase):
    def test_sealed_seed_sets(self):
        self.assertEqual(len(DEV_SEEDS),3)
        self.assertEqual(len(FRESH_SEEDS),5)
        self.assertFalse(set(DEV_SEEDS)&set(FRESH_SEEDS))
        self.assertEqual(len(ARMS),6)

    def test_seed_validation(self):
        for f in (lambda:partition(0),lambda:run_seed(True,'full352'),
                  lambda:run_seed(DEV_SEEDS[0],'none'),lambda:study((DEV_SEEDS[0],DEV_SEEDS[0]))):
            with self.assertRaises(ValueError):f()

    def test_balanced_disjoint_partitions(self):
        for seed in DEV_SEEDS:
            p=partition(seed)
            self.assertFalse(p['depends_on_teacher'])
            self.assertEqual(tuple(len(p[k]) for k in ('train','val','test')),(32,8,16))
            self.assertEqual(len(set(p['train']+p['val']+p['test'])),56)
            for name in ('train','val','test'):
                self.assertEqual({a for a,b in p[name]},set(range(8)))
                self.assertEqual({b for a,b in p[name]},set(range(8)))

    def test_teacher_blind_sentences(self):
        seed=DEV_SEEDS[0]
        for split,n in (('train',256),('val',96),('test',128)):
            s=sentences(seed,split,n)
            self.assertEqual(len(set(s)),n)
            self.assertEqual(set((v.agent,v.patient) for v in s),set(partition(seed)[split]))

    def test_fixed_budget_and_no_repeated_questions(self):
        seed=DEV_SEEDS[0]
        tr=sentences(seed,'train',TRAIN_SENTENCES)
        vl=sentences(seed,'val',VAL_SENTENCES)
        tx,_,_=encode_stage(tr,5)
        vx,_,_=encode_stage(vl,5)
        for mode in BUDGETS:
            asked=[]
            def oracle(p,i):asked.append((p,i));return 0
            q=query_current(FakeRoutes(),tx,vx,oracle,seed=seed,stage=5,mode=mode)
            self.assertEqual(q['total_labels'],len(asked))
            self.assertEqual(len(set(asked)),len(asked))
            self.assertLessEqual(q['total_labels'],sum(BUDGETS[mode]))
            self.assertEqual(q['future_preview'],0)
            self.assertEqual(q['old_label_replay'],0)

    def test_label_oracle_is_queried_only_after_selecting_input(self):
        seed=DEV_SEEDS[0]
        tr=sentences(seed,'train',TRAIN_SENTENCES)
        vl=sentences(seed,'val',VAL_SENTENCES)
        tx,_,_=encode_stage(tr,5)
        vx,_,_=encode_stage(vl,5)
        calls=[]
        def judge(p,i):
            calls.append((p,i))
            # Predictions depend on forms only, NOT labels previously unseen.
            return int(i%5)
        q=query_current(FakeRoutes(),tx,vx,judge,seed=seed,stage=5,mode='disagreement16')
        self.assertEqual(calls,[(v['part'],v['index']) for v in q['asked']])
        self.assertLessEqual(len(calls),16)

    def test_all_modes_have_structurally_different_witness_set(self):
        seed=DEV_SEEDS[0]
        tr=sentences(seed,'train',TRAIN_SENTENCES)
        vl=sentences(seed,'val',VAL_SENTENCES)
        tx,_,_=encode_stage(tr,5)
        vx,_,_=encode_stage(vl,5)
        def fake(p,i):return 0
        a=query_current(FakeRoutes(),tx,vx,fake,seed=seed,stage=5,mode='random32')
        b=query_current(FakeRoutes(),tx,vx,fake,seed=seed,stage=5,mode='disagreement32')
        self.assertNotEqual(a['asked'],b['asked'])

    @classmethod
    def setUpClass(cls):
        # Exactly one development seed; no fresh-seed model training in tests.
        cls.ref=run_seed(DEV_SEEDS[0],'full352')
        cls.active=run_seed(DEV_SEEDS[0],'disagreement32')
        cls.tiny=run_seed(DEV_SEEDS[0],'disagreement16')

    def test_runtime_no_replay_and_native_freezing(self):
        for r in (self.ref,self.active,self.tiny):
            self.assertTrue(r['no_old_labels_replayed'])
            self.assertTrue(r['no_test_truth_leak'])
            self.assertTrue(r['native_base_frozen_after_first'])
            self.assertTrue(r['old_route_weights_stable'])
            self.assertEqual(r['net_forgetting'],0)
            self.assertEqual(len(r['stages']),11)

    def test_matched_route_decision_budget_has_actual_label_savings(self):
        self.assertEqual(self.active['final_correct'],self.ref['final_correct'])
        self.assertEqual(self.active['reused'],self.ref['reused'])
        self.assertLess(self.active['unique_current_labels'],self.ref['unique_current_labels'])
        self.assertEqual(self.active['false_reuse'],0)
        self.assertEqual(self.active['subthreshold_reuse'],0)

    def test_undertrained_adapter_reuse_is_explicitly_audited(self):
        self.assertEqual(self.tiny['false_reuse'],0)
        self.assertGreater(self.tiny['subthreshold_reuse'],0)
        bad=[s for s in self.tiny['stages'] if s['subthreshold_reuse_audit_only']]
        self.assertTrue(any(s['train_correct']<math.ceil(REUSE_MIN_FRAC*256) or
                            s['val_correct']<math.ceil(REUSE_MIN_FRAC*96) for s in bad))

    def test_reused_tasks_consume_at_most_32_not_352(self):
        for r,lim in ((self.active,32),(self.tiny,16)):
            for stage in r['stages']:
                if stage['reused']:
                    self.assertLessEqual(stage['queried_unique_labels'],lim)
                    self.assertEqual(stage['optimizer_steps'],0)
                else:
                    self.assertEqual(stage['queried_unique_labels'],352)

    def test_novel_tasks_cannot_hide_training_annotation_cost(self):
        for s in self.active['stages']:
            if s['task'] in ('FIRST_NOUN','SECOND_NOUN'):
                self.assertFalse(s['reused'])
                self.assertEqual(s['queried_unique_labels'],352)

    def test_teacher_defined_rare_exception_control_is_teacher_blind(self):
        p=self.active['sparse_rule_control']
        self.assertTrue(p['teacher_rule_was_not_given_to_learner'])
        self.assertFalse(p['future_truth_used_to_select_queries'])
        self.assertFalse(p['accepted_false_equivalence'])
        self.assertGreater(p['hidden_teacher_exceptions_in_full_train_and_val'],0)
        self.assertGreater(p['hidden_teacher_exceptions_in_heldout'],0)
        self.assertLessEqual(p['current_labels_queried'],32)

    def test_sparse_exception_indistinguishable_if_not_queried(self):
        probe=rare_miss_probe(DEV_SEEDS[0],'disagreement16')
        self.assertEqual(probe['queries'],16)
        self.assertTrue(probe['accepted'])
        self.assertTrue(probe['unseen_possible_counterexample'])
        self.assertTrue(probe['would_be_wrong_if_true_label_changed_only_there'])

if __name__=='__main__':unittest.main()
