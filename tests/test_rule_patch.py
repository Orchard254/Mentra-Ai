"""V24 bounded patch learner development/invariants, never reserved fresh seeds."""
import unittest
from mentra.rule_patch import OnlineRulePatch, POLICIES
from mentra.blind_partitions import blind_partition
from mentra.blind_reuse import CLAUSES,STATES

BANK=tuple(s&1 for s in STATES)
P=blind_partition(49301)
BASE=tuple((s,BANK[s]) for s in P['ordinary_states'])


def new(policy='patch_active',ordinary=BASE):
    return OnlineRulePatch(BANK,ordinary,P['witness_states'],policy=policy,seed=49301)


def finish(learner,rule=None):
    for _ in range(20):
        q=learner.next_query()
        target=BANK[q] ^ int(rule is not None and q&rule[0]==rule[1])
        learner.observe(q,target)
    return learner

class RulePatchTests(unittest.TestCase):
    def test_budget_and_no_raw_rows(self):
        for policy in POLICIES:
            a=finish(new(policy))
            x=a.report()
            self.assertEqual(x['observed_state_mask_bits'],32)
            self.assertEqual(x['retained_labeled_rows'],0)
            self.assertFalse(x['retained_raw_example_history'])
            self.assertEqual(x['future_request_input_preview'],0)

    def test_honest_unchanged_active_fixed_same(self):
        a=finish(new('patch_active'));b=finish(new('patch_fixed'))
        self.assertEqual(a.survivors,b.survivors)
        self.assertTrue(a.report()['old_operator_still_consistent'])

    def test_rare_patch_can_predict_changed_value_after_evidence(self):
        # Construct a teacher-known rule, but do not pass it to the learner.
        rule=CLAUSES[0]
        ordinary=tuple((s,BANK[s]^int(s&rule[0]==rule[1])) for s in P['ordinary_states'])
        a=finish(new(ordinary=ordinary),rule)
        self.assertFalse(a.report()['old_operator_still_consistent'])
        self.assertTrue(a.report()['actionable_revised_concept'])
        self.assertGreaterEqual(a.report()['distinct_counterexamples'],3)
        futures=P['future_request_states']
        self.assertTrue(any(a.predict(s)!=BANK[s] for s in futures if a.predict(s) is not None))
        for s in futures:
            predicted=a.predict(s)
            if predicted is not None:
                self.assertEqual(predicted,BANK[s]^int(s&rule[0]==rule[1]))

    def test_one_corrupt_witness_does_not_become_actionable(self):
        a=new()
        for i in range(20):
            q=a.next_query();a.observe(q,BANK[q]^int(i==0))
        self.assertEqual(a.report()['distinct_counterexamples'],1)
        self.assertFalse(a.report()['actionable_revised_concept'])
        self.assertTrue(all(a.predict(s) is None for s in P['future_request_states']))

    def test_incomplete_and_old_examples_fail(self):
        x=new()
        with self.assertRaisesRegex(ValueError,'INCOMPLETE_EVIDENCE'):x.predict(63)
        a=finish(x)
        with self.assertRaisesRegex(ValueError,'OBSERVED_INPUT_NOT_HELDOUT'):
            a.predict(P['ordinary_states'][0])

    def test_invalid_false_feedback_fail_closed_when_no_hypotheses(self):
        a=new()
        for i in range(20):
            s=a.next_query();a.observe(s,1-BANK[s])
        self.assertEqual(a.report()['remaining_hypotheses'],0)
        self.assertTrue(all(a.predict(s) is None for s in P['future_request_states']))

    def test_external_invalidation_stops_predictions(self):
        a=finish(new());a.invalidate()
        self.assertTrue(all(a.predict(s) is None for s in P['future_request_states']))

    def test_reject_duplicates_and_types(self):
        with self.assertRaisesRegex(ValueError,'DUPLICATE_ORDINARY'):
            new(ordinary=(BASE[0],)*12)
        a=new();q=a.next_query()
        with self.assertRaisesRegex(ValueError,'INVALID_WITNESS_LABEL'):a.observe(q,True)
        with self.assertRaisesRegex(ValueError,'INVALID_WITNESS_ORDER'):a.observe(-1,0)

    def test_bad_request_bool_rejected(self):
        a=finish(new())
        with self.assertRaisesRegex(ValueError,'INVALID_UNSEEN_INPUT'):a.predict(True)

if __name__=='__main__':unittest.main()
