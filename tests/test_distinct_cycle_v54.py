"""V54 integration checks using authentic V51 development pools, not sealed seeds."""
import unittest
from mentra.distinct_cycle_v54 import (plan_distinct_cycle_queries,
                                       distinct_verified_discover, CyclePlanError)
from mentra.active_cycle_v53 import plan_cycle_queries
from mentra.discovered_binding_v51 import development_paid_pools
from mentra.native_verifier_feedback_v46 import examples, allowed, state
from mentra.context_binding_v50 import encode_observation

DEV = (64701, 64702, 64703)


def oracle(plan, seed, mapping):
    lookup = {}
    for row in examples(seed, 'train'):
        if not allowed(row):
            continue
        observed = tuple(mapping[k] for k in
                         encode_observation(row.tokens(), seed, 'train'))
        hidden = state(row)
        if observed in lookup and lookup[observed] != hidden:
            raise AssertionError('AMBIGUOUS_TRAIN_ORACLE')
        lookup[observed] = hidden
    replies = []
    for left, right, channel in plan.queries:
        if left not in lookup or right not in lookup:
            raise AssertionError('QUERY_OUTSIDE_TRAIN')
        replies.append((left, right, channel,
                        int(lookup[left][channel] == lookup[right][channel])))
    return tuple(replies)


class V54NativeDevelopmentTests(unittest.TestCase):
    def test_all_six_calibrations_reject_every_single_flip(self):
        for seed in DEV:
            for codebook in ('A', 'B'):
                with self.subTest(seed=seed, codebook=codebook):
                    transitions, feedback, mapping = development_paid_pools(
                        seed, action_count=256, verifier_count=64, namespace=codebook)
                    plan = plan_distinct_cycle_queries(transitions, feedback)
                    old = plan_cycle_queries(transitions, feedback)
                    self.assertEqual(plan.extra_verifier_bits_required,
                                     old.extra_verifier_bits_required)
                    self.assertEqual(plan.original_claim_repeats, 0)
                    self.assertEqual(plan.repeated_extra_query_signatures, 0)
                    answers = oracle(plan, seed, mapping)
                    parsed, meta = distinct_verified_discover(
                        transitions, feedback, answers)
                    self.assertEqual(meta['total_paid_verifier_bits'],
                                     len(feedback) + len(answers))
                    self.assertEqual(len(parsed.infer(feedback[0][0])), 4)
                    for i, (a, b, channel, bit) in enumerate(feedback):
                        corrupted = list(feedback)
                        corrupted[i] = (a, b, channel, 1-bit)
                        with self.assertRaisesRegex(
                                CyclePlanError, 'CONTRADICTORY'):
                            distinct_verified_discover(transitions, corrupted,
                                                       answers)
                    for i, (a, b, channel, bit) in enumerate(answers):
                        corrupted = list(answers)
                        corrupted[i] = (a, b, channel, 1-bit)
                        with self.assertRaisesRegex(
                                CyclePlanError, 'CONTRADICTORY'):
                            distinct_verified_discover(transitions, feedback,
                                                       corrupted)

    def test_learner_planning_is_answer_blind(self):
        t, f, _ = development_paid_pools(DEV[0], action_count=256,
                                         verifier_count=64)
        original = plan_distinct_cycle_queries(t, f)
        changed = [(a, b, j, 1-bit) for a, b, j, bit in f]
        self.assertEqual(original, plan_distinct_cycle_queries(t, changed))

    def test_wrong_shape_missing_bits_and_reordered_query_refused(self):
        t, f, mapping = development_paid_pools(DEV[0], action_count=256,
                                                verifier_count=64)
        plan = plan_distinct_cycle_queries(t, f)
        replies = oracle(plan, DEV[0], mapping)
        with self.assertRaisesRegex(CyclePlanError, 'MISSING_OR_EXTRA'):
            distinct_verified_discover(t, f, replies[:-1])
        a, b, j, bit = replies[0]
        with self.assertRaisesRegex(CyclePlanError, 'INVALID_CHALLENGE_TYPES'):
            distinct_verified_discover(t, f,
                                       ((a, b, j, True),) + replies[1:])
        with self.assertRaisesRegex(CyclePlanError, 'UNREQUESTED'):
            distinct_verified_discover(t, f,
                                       ((b, a, j, bit),) + replies[1:])

    def test_protected_evaluation_seeds_remain_rejected(self):
        for seed in (64801, 64802, 64803, 64804, 64805):
            with self.assertRaises(ValueError):
                development_paid_pools(seed, action_count=256, verifier_count=64)


if __name__ == '__main__':
    unittest.main()
