"""V52 fail-closed tests: bridge evidence must be independently challenged."""
import unittest
from unittest.mock import patch
from mentra.discovered_binding_v51 import development_paid_pools, discover, UnsupportedGrammar
from mentra.feedback_integrity_v52 import (plan_challenges, verified_discover, UncorroboratedFeedback)
from scripts.benchmark_v52_feedback_integrity_dev import _replies, run_seed, study

SEED=64701

class V52BridgeIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t,cls.f,cls.mapping=development_paid_pools(SEED,action_count=256,verifier_count=64)
        cls.plan=plan_challenges(cls.t,cls.f)
        cls.answers=_replies(cls.plan,cls.f,SEED,cls.mapping)

    def test_topology_counts_and_query_cost(self):
        self.assertEqual(len(self.plan.bridge_indices),64)
        self.assertEqual(len(self.plan.cycle_indices),0)
        self.assertEqual(self.plan.initial_verifier_bits,64)
        self.assertEqual(self.plan.extra_verifier_bits_required,128)
        self.assertEqual(len(self.answers),64)
        self.assertTrue(all(len(x)==2 for x in self.answers.values()))

    def test_clean_repeated_queries_match_a_real_oracle_without_reusing_original_bit(self):
        assert self.plan.bridge_indices
        first=self.plan.bridge_indices[0]
        changed=list(self.f)
        a,b,j,e=changed[first];changed[first]=(a,b,j,1-e)
        # Simulated teacher source remains authoritative even when original
        # feedback transcript is corrupted.
        self.assertEqual(_replies(self.plan,changed,SEED,self.mapping),self.answers)
        parser,meta=verified_discover(self.t,changed,self.answers)
        self.assertEqual(meta['repaired_bridge_indices'],(first,))
        self.assertEqual(meta['total_paid_verifier_bits'],192)
        self.assertEqual(parser,discover(self.t,self.f,require_full_budget=False))

    def test_no_independent_queries_is_refused(self):
        for answers in ({},None,{0:(1,1)}):
            with self.assertRaisesRegex(UncorroboratedFeedback,'MISSING_OR_EXTRA'):
                verified_discover(self.t,self.f,answers)

    def test_wrong_numbers_of_confirmation_queries_refused(self):
        idx=self.plan.bridge_indices[0]
        for malformed in ((),(1,),(0,1,0),(True,True),(2,2),('1','1')):
            changed=dict(self.answers);changed[idx]=malformed
            with self.subTest(malformed=malformed),self.assertRaisesRegex(UncorroboratedFeedback,'INVALID_CONFIRMATION_BITS'):
                verified_discover(self.t,self.f,changed)

    def test_conflicting_repeats_fail_closed(self):
        changed=dict(self.answers)
        i=self.plan.bridge_indices[0];changed[i]=(0,1)
        with self.assertRaisesRegex(UncorroboratedFeedback,'CHALLENGE_DISAGREEMENT'):
            verified_discover(self.t,self.f,changed)

    def test_all_corroborated_clean_queries_do_not_change_parser(self):
        recovered,meta=verified_discover(self.t,self.f,self.answers)
        original=discover(self.t,self.f,require_full_budget=False)
        self.assertEqual(recovered,original)
        self.assertEqual(meta['original_answer_replacements'],0)
        self.assertEqual(meta['extra_independent_verifier_bits'],128)

    def test_structure_plan_cannot_use_teacher_state_or_test_labels(self):
        from mentra import native_verifier_feedback_v46 as v46
        with patch.object(v46,'state',side_effect=AssertionError('TEACHER_LEAK')):
            plan=plan_challenges(self.t,self.f)
            parser,meta=verified_discover(self.t,self.f,self.answers)
        self.assertEqual(plan,self.plan)
        self.assertEqual(meta['original_answer_replacements'],0)

    def test_single_corrupted_verifier_does_not_change_bridge_topology(self):
        first=self.plan.bridge_indices[0]
        changed=list(self.f);a,b,j,e=changed[first];changed[first]=(a,b,j,1-e)
        self.assertEqual(plan_challenges(self.t,changed),self.plan)

    def test_corrupted_cycle_refused_not_silently_corrected(self):
        t,f,mapping=development_paid_pools(64702,action_count=256,verifier_count=64)
        plan=plan_challenges(t,f)
        self.assertEqual(len(plan.cycle_indices),6)
        good=_replies(plan,f,64702,mapping)
        i=plan.cycle_indices[0];altered=list(f);a,b,j,e=altered[i];altered[i]=(a,b,j,1-e)
        with self.assertRaisesRegex(UncorroboratedFeedback,'INCONSISTENT_OR_UNIDENTIFIABLE_GRAPH'):
            verified_discover(t,altered,good)

    def test_wrong_multiple_swaps_fail_without_inventing_rule(self):
        b,a,c,j=self.t[0]
        wrong=list(b);wrong[4],wrong[5]=wrong[5],wrong[4]
        wrong[6],wrong[7]=wrong[7],wrong[6]
        bad=list(self.t);bad[0]=(b,tuple(wrong),b,j)
        with self.assertRaisesRegex(UnsupportedGrammar,'NOT_SINGLE_PAIR_SWAP'):
            plan_challenges(bad,self.f)

    def test_noninvolutive_three_cycle_refused(self):
        b,a,c,j=self.t[0]
        b=list(b);after=b.copy();after[4],after[5],after[6]=b[5],b[6],b[4]
        twice=after.copy();twice[4],twice[5],twice[6]=after[5],after[6],after[4]
        bad=list(self.t);bad[0]=(tuple(b),tuple(after),tuple(twice),j)
        with self.assertRaisesRegex(UnsupportedGrammar,'NOT_AN_INVOLUTION'):
            plan_challenges(bad,self.f)

    def test_context_key_rewrite_and_unknown_vocab_refused(self):
        b,a,c,j=self.t[0]
        row=list(a);row[0]=63
        bad=list(self.t);bad[0]=(b,tuple(row),c,j)
        with self.assertRaises(UnsupportedGrammar):plan_challenges(bad,self.f)

    def test_invalid_feedback_shapes_or_types_refused(self):
        for record in ((1,2),(self.f[0][0],self.f[0][1],0,True),
                       (self.f[0][0],self.f[0][1],7,1)):
            altered=list(self.f);altered[0]=record
            with self.assertRaises(UnsupportedGrammar):plan_challenges(self.t,altered)

    def test_no_unknown_seed_or_namespace_access(self):
        for seed in (64801,64802,64803,64804,64805,64704):
            with self.assertRaises(ValueError):run_seed(seed)
            with self.assertRaises(ValueError):study([seed])
        with self.assertRaises(ValueError):run_seed(SEED,'Z')
        with self.assertRaises(ValueError):study([SEED,SEED])

    def test_correlated_two_wrong_confirmations_cannot_be_guaranteed_safe(self):
        # An adversary controlling BOTH additional answers violates V52's
        # one-corruption assumption. At least one bridge can be silently
        # accepted (even if this benchmark's heldout test remains correct).
        accepted=False
        for i in self.plan.bridge_indices:
            bad=dict(self.answers);v=self.answers[i][0];bad[i]=(1-v,1-v)
            try:
                _,meta=verified_discover(self.t,self.f,bad)
                if meta['original_answer_replacements']==1:
                    accepted=True;break
            except UncorroboratedFeedback:pass
        self.assertTrue(accepted,'UNEXPECTED_ALL_BAD_DOUBLE_CONFIRMS_REFUSED')

    def test_three_seed_development_summary_and_injected_flip_control(self):
        r=study((64701,64702,64703),('A',))
        s=r['summary']
        self.assertEqual(s['calibration_runs'],3)
        self.assertEqual(s['new_correct'],1920)
        self.assertEqual(s['new_covered'],1920)
        self.assertEqual(s['flip_outcomes'],{'repaired_bridge':186,'refused_cycle_contradiction':6})
        self.assertEqual(s['silent_wrong_acceptances'],0)
        self.assertEqual(s['base_verifier_bits'],192)
        self.assertEqual(s['additional_verifier_bits'],372)

if __name__=='__main__':unittest.main()
