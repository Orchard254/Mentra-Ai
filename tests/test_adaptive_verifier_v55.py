"""V55 development-only adaptive gate: exhaustive repair-input audit.

Uses only historical seeds. The expensive native symbolic parser is run on
two representative corruptions per calibration, not on all 626 counterfactuals.
The separate parity graph tests audit the whole single-bit flip set.
"""
import unittest
from mentra.adaptive_verifier_v55 import (
    adaptive_discover, repair_original, fallback_plan,
    FallbackRequired, FallbackRefused)
from mentra.distinct_cycle_v54 import plan_distinct_cycle_queries, CyclePlanError
from mentra.active_cycle_v53 import plan_cycle_queries
from mentra.discovered_binding_v51 import development_paid_pools
from mentra.native_verifier_feedback_v46 import examples, allowed, state
from mentra.context_binding_v50 import encode_observation


def paid_oracle(seed, mapping, queries):
    lookup = {}
    for row in examples(seed, 'train'):
        if not allowed(row):
            continue
        obs = tuple(mapping[k] for k in
                    encode_observation(row.tokens(), seed, 'train'))
        truth = state(row)
        if obs in lookup and lookup[obs] != truth:
            raise AssertionError('TRAIN_OBSERVATION_AMBIGUOUS')
        lookup[obs] = truth
    return tuple((a, b, j, int(lookup[a][j] == lookup[b][j]))
                 for a, b, j in queries)


def flip(pool, i):
    out = list(pool)
    a, b, j, e = out[i]
    out[i] = (a, b, j, 1-e)
    return tuple(out)


class V55Development(unittest.TestCase):
    def test_one_bit_repair_input_invariance_all_six(self):
        total = 0
        for seed in (64701, 64702, 64703):
            for book in ('A', 'B'):
                with self.subTest(seed=seed, codebook=book):
                    t, f, mapping = development_paid_pools(
                        seed, action_count=256, verifier_count=64,
                        namespace=book)
                    q = plan_distinct_cycle_queries(t, f)
                    extra = paid_oracle(seed, mapping, q.queries)
                    repeated = {i: (e, e) for i, (a,b,j,e) in enumerate(f)}
                    decoder, fast = adaptive_discover(t, f, extra)
                    self.assertEqual(fast['mode'], 'fast')
                    self.assertEqual(fast['total_paid_bits'],
                                     len(f)+len(extra))
                    for i in range(len(f)):
                        fixed, changed = repair_original(flip(f, i), repeated)
                        self.assertEqual(fixed, tuple(f))
                        self.assertEqual(changed, (i,))
                        total += 1
                    # A wrong extra verifier answer is discarded on fallback;
                    # repaired original claims remain identical.
                    for i in range(len(extra)):
                        fixed, changed = repair_original(f, repeated)
                        self.assertEqual(fixed, tuple(f))
                        self.assertEqual(changed, ())
                        total += 1
                    # Representative actual native V51 discover() recovery.
                    candidate = plan_cycle_queries(t, f)
                    suspect = (candidate.cycle_indices[0]
                               if candidate.cycle_indices else 0)
                    corrupted_original = flip(f, suspect)
                    with self.assertRaises(FallbackRequired):
                        adaptive_discover(t, corrupted_original, extra)
                    recovered, audit = adaptive_discover(
                        t, corrupted_original, extra,
                        fallback_replies=repeated)
                    self.assertEqual(audit['mode'], 'fallback')
                    self.assertEqual(audit['total_paid_bits'],
                                     len(f)+len(extra)+2*len(f))
                    self.assertEqual(recovered.infer(f[0][0]),
                                     decoder.infer(f[0][0]))
                    corrupted_extra = flip(extra, 0)
                    with self.assertRaises(FallbackRequired):
                        adaptive_discover(t, f, corrupted_extra)
                    recovered, audit = adaptive_discover(
                        t, f, corrupted_extra,
                        fallback_replies=repeated)
                    self.assertEqual(recovered.infer(f[0][0]),
                                     decoder.infer(f[0][0]))
        self.assertEqual(total, 626)

    def test_fallback_fail_closed_on_missing_disagreeing_or_boolean_replies(self):
        t, f, mapping = development_paid_pools(
            64701, action_count=256, verifier_count=64)
        q = plan_distinct_cycle_queries(t, f)
        extra = paid_oracle(64701, mapping, q.queries)
        repeated = {i: (e, e) for i, (a,b,j,e) in enumerate(f)}
        bad = flip(f, 0)
        self.assertEqual(fallback_plan(f).required_new_bits, 128)
        with self.assertRaisesRegex(FallbackRefused, 'MISSING_OR_EXTRA'):
            adaptive_discover(t, bad, extra, fallback_replies={})
        malformed = dict(repeated); malformed[0] = (True, True)
        with self.assertRaisesRegex(FallbackRefused, 'MALFORMED'):
            adaptive_discover(t, bad, extra, fallback_replies=malformed)
        disagree = dict(repeated); disagree[0] = (0, 1)
        with self.assertRaisesRegex(FallbackRefused, 'DISAGREE'):
            adaptive_discover(t, bad, extra, fallback_replies=disagree)
        with self.assertRaisesRegex(FallbackRefused, 'UNREQUESTED_FALLBACK'):
            adaptive_discover(t, f, extra, fallback_replies=repeated)

    def test_malformed_v54_evidence_cannot_trigger_fallback_bypass(self):
        t, f, mapping = development_paid_pools(
            64701, action_count=256, verifier_count=64)
        q = plan_distinct_cycle_queries(t, f)
        extra = paid_oracle(64701, mapping, q.queries)
        repeat = {i: (e, e) for i, (a,b,j,e) in enumerate(f)}
        with self.assertRaisesRegex(CyclePlanError, 'MISSING_OR_EXTRA'):
            adaptive_discover(t, f, extra[:-1], fallback_replies=repeat)

    def test_protected_seeds_not_opened(self):
        for seed in (64801,64802,64803,64804,64805):
            with self.assertRaises(ValueError):
                development_paid_pools(seed, action_count=256, verifier_count=64)


if __name__ == '__main__':
    unittest.main()
