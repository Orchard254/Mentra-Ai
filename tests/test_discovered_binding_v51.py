"""V51: structural learning baseline and fail-closed negative controls."""
import unittest
from collections import Counter
from unittest import mock
import torch
from mentra import native_verifier_feedback_v46 as teacher
from mentra.context_binding_v50 import encode_observation,split_orders,layout_orders
from mentra.discovered_binding_v51 import (discover,development_paid_pools,
    UnsupportedGrammar,ContradictoryFeedback,infer_swap_pair,_row)
from scripts.benchmark_v51_discovery_dev import one,study,BUDGETS

SEED=teacher.DEV_SEEDS[0]

class PairDiscoveryV51Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t,cls.f,cls.mapping=development_paid_pools(SEED,action_count=256,verifier_count=64)
        cls.parser=discover(cls.t,cls.f,require_full_budget=False)
        cls.train=teacher.examples(SEED,'train')
        cls.test=teacher.examples(SEED,'test')

    def test_unknown_codebook_and_pair_mappings_recovered(self):
        expected={tuple(sorted((self.mapping[a],self.mapping[b])))
                  for a,b in ((8,9),(10,11),(12,13),(14,15))}
        self.assertEqual(set(self.parser.pairs),expected)
        self.assertEqual(len(set(self.parser.key_tokens)),4)
        self.assertEqual(set(dict(self.parser.key_to_pair).values()),set(range(4)))
        self.assertEqual(self.parser.paid_actions,256)
        self.assertEqual(self.parser.paid_verifier_bits,64)
        self.assertEqual(self.parser.summary()['trainable_parameters'],0)

    def test_parity_orientations_are_consistent_without_state_supervision(self):
        true=[(r.voice,r.verb%2,r.negative,r.past) for r in self.test]
        rows=[tuple(self.mapping[v] for v in encode_observation(r.tokens(),SEED,'test')) for r in self.test]
        out=[self.parser.infer(row) for row in rows]
        for j in range(4):
            equal=sum(a[j]==b[j] for a,b in zip(true,out))
            self.assertIn(equal,(0,128))

    def test_unseen_codebook_refused_until_new_paid_calibration(self):
        tb,fb,mb=development_paid_pools(SEED,action_count=256,verifier_count=64,namespace='B')
        row=tuple(mb[v] for v in encode_observation(self.test[0].tokens(),SEED,'test'))
        with self.assertRaisesRegex(UnsupportedGrammar,'UNSEEN_OR_MISSING_CODEBOOK'):
            self.parser.infer(row)
        newer=discover(tb,fb,require_full_budget=False)
        self.assertEqual(len(newer.infer(row)),4)
        self.assertNotEqual(self.parser.pairs,newer.pairs)

    def test_pair_flip_must_be_a_single_atomic_involution(self):
        b,a,c,j=self.t[0]
        self.assertEqual(len(infer_swap_pair(b,a,c)),2)
        wrong=list(a);wrong[4],wrong[6]=wrong[6],wrong[4]
        with self.assertRaises(UnsupportedGrammar):infer_swap_pair(b,wrong,c)
        with self.assertRaises(UnsupportedGrammar):infer_swap_pair(b,a,a)
        with self.assertRaises(UnsupportedGrammar):infer_swap_pair(b,b,c)

    def test_violating_unique_token_and_vocab_assumptions_refuses(self):
        row=list(self.t[0][0]);row[0]=row[1]
        with self.assertRaises(UnsupportedGrammar):self.parser.infer(row)
        for r in ([1,2,3],list(range(12))+[5],['a']*12):
            with self.assertRaises(UnsupportedGrammar):_row(r)
        row=list(self.t[0][0]);row[0]=63
        with self.assertRaises(UnsupportedGrammar):self.parser.infer(row)

    def test_invalid_feedback_cycle_rejected(self):
        x=self.f[0][0]
        bad=list(self.f);bad[0]=(x,x,0,0)
        with self.assertRaises(ContradictoryFeedback):discover(self.t,bad,require_full_budget=False)

    def test_missing_action_labels_rejected(self):
        wrong=[(b,a,c,0) for b,a,c,_ in self.t]
        with self.assertRaises(UnsupportedGrammar):discover(wrong,self.f,require_full_budget=False)

    def test_known_key_roles_permuted_and_reidentified_without_oracle(self):
        def reorder(row):return (row[1],row[2],row[3],row[0])+row[4:]
        t=[(reorder(b),reorder(a),reorder(c),j) for b,a,c,j in self.t]
        f=[(reorder(a),reorder(b),j,e) for a,b,j,e in self.f]
        model=discover(t,f,require_full_budget=False)
        self.assertEqual(model.action_to_key_position,(3,0,1,2))
        example=tuple(self.mapping[v] for v in encode_observation(self.test[0].tokens(),SEED,'test'))
        self.assertEqual(model.infer(reorder(example)),self.parser.infer(example))

    def test_no_engineered_orientation_extractor_needed(self):
        import mentra.context_binding_v50 as v50
        with mock.patch.object(v50,'orientations',side_effect=AssertionError('ORACLE_USED')):
            model=discover(self.t,self.f,require_full_budget=False)
            self.assertEqual(model.pairs,self.parser.pairs)

    def test_train_and_eval_permutations_separate(self):
        for fn in (split_orders,layout_orders):
            x=fn();self.assertEqual(len(x['train']),12)
            self.assertFalse(set(x['train'])&set(x['test']))
        observed=set()
        for r in self.train[:128]:
            observed.add(tuple(self.mapping[v] for v in encode_observation(r.tokens(),SEED,'train')))
        for r in self.test:
            test_row=tuple(self.mapping[v] for v in encode_observation(r.tokens(),SEED,'test'))
            self.assertNotIn(test_row,observed)

    def test_source_states_forbidden_in_all_training_evidence(self):
        hidden=set(teacher.HELDOUT_STATES)
        def state_of(row):
            native={v:k for k,v in self.mapping.items()}
            base=tuple(native[k] for k in row)
            # TEST-ONLY use V50's privileged physical-pair detector.
            from mentra.context_binding_v50 import orientations
            x=orientations(torch.tensor([base],dtype=torch.long))[0]
            return tuple(int(x[base[j]-20]>0) for j in range(4))
        for b,a,c,j in self.t:
            for r in (b,a,c):self.assertNotIn(state_of(r),hidden)
        for a,b,j,e in self.f:
            for r in (a,b):self.assertNotIn(state_of(r),hidden)

    def test_verifier_query_selection_unstratified_by_answer(self):
        self.assertEqual(Counter(j for a,b,j,e in self.f),{0:16,1:16,2:16,3:16})
        # No requirement that each label has an equal count. The simulator
        # queries pairs BEFORE consulting the teacher equality bit.
        equal=Counter(e for a,b,j,e in self.f)
        self.assertEqual(sum(equal.values()),64)
        self.assertEqual(len(equal),2)

    def test_reproduction_and_honest_budget_refusals(self):
        res=one(SEED,256,64,('A','B'))
        self.assertEqual(res['arms']['A']['test']['new_correct'],640)
        self.assertEqual(res['arms']['B']['test']['new_covered'],640)
        self.assertTrue(res['arms']['A']['test']['complete_chain'])
        low=one(SEED,64,64,('A',))
        self.assertEqual(low['arms']['A']['status'],'refused')
        self.assertEqual(low['arms']['A']['test']['new_covered'],0)

    def test_no_sealed_seed_or_unapproved_budget(self):
        for seed in (64801,64802,64803,64804,64805,64704):
            with self.assertRaises(ValueError):development_paid_pools(seed)
            with self.assertRaises(ValueError):one(seed)
            with self.assertRaises(ValueError):study([seed])
        for count in (0,1,17,255,1024,True):
            with self.assertRaises(ValueError):development_paid_pools(SEED,action_count=count)
        for count in (0,1,33,513,True):
            with self.assertRaises(ValueError):development_paid_pools(SEED,verifier_count=count)
        with self.assertRaises(ValueError):one(SEED,64,128)

    def test_full_budget_only_when_claiming_512_each(self):
        with self.assertRaisesRegex(UnsupportedGrammar,'WRONG_PAID_BUDGET'):
            discover(self.t,self.f)
        self.assertEqual(discover(self.t,self.f,require_full_budget=False).paid_actions,256)

if __name__=='__main__':unittest.main()
