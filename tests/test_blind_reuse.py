"""V23 prototype only: development/invariant tests, no reserved seeds."""
import unittest
from mentra.blind_reuse import BlindReuse, POLICIES, CLAUSES, FLIPS, STATES

BANK = tuple((s >> 1) & 1 for s in STATES)
ORDINARY = tuple((s, BANK[s]) for s in range(12))
POOL = tuple(range(12, 52))


def make(policy='blind_active', ordinary=ORDINARY):
    return BlindReuse(BANK, ordinary, POOL, policy=policy, seed=11)


def finish(guard):
    for _ in range(20):
        q = guard.next_query()
        guard.observe(q, BANK[q])
    return guard


class BlindReuseTests(unittest.TestCase):
    def test_same_preengineered_family_as_v22(self):
        self.assertEqual(len(CLAUSES), 400)
        self.assertEqual(len(FLIPS), 64)
        self.assertEqual(len(POLICIES), 3)

    def test_no_future_request_inputs_at_creation(self):
        for p in POLICIES:
            gate = finish(make(p))
            self.assertEqual(gate.report()['future_request_inputs_seen_prequery'], 0)
            self.assertEqual(gate.report()['witness_labels'], 20)

    def test_no_identical_training_examples_as_future_query(self):
        gate = finish(make())
        for s in range(52, 64):
            self.assertIn(gate.predict(s), (None, BANK[s]))
        with self.assertRaisesRegex(ValueError, 'NOT_AN_UNSEEN_REQUEST'):
            gate.predict(0)
        with self.assertRaisesRegex(ValueError, 'NOT_AN_UNSEEN_REQUEST'):
            gate.predict(gate.answers[0][0])

    def test_honest_active_and_fixed_identical_schedule(self):
        a, b = finish(make('blind_active')), finish(make('blind_fixed'))
        self.assertEqual([s for s, _ in a.answers], [s for s, _ in b.answers])
        self.assertEqual(a.survivors, b.survivors)

    def test_equal_witness_budgets_and_unique_inputs(self):
        for p in POLICIES:
            gate = finish(make(p))
            self.assertEqual(len({s for s, _ in gate.answers}), 20)
            self.assertEqual(len(gate.answers), 20)

    def test_ordinary_contradiction_refuses_old_skill(self):
        altered = list(ORDINARY)
        altered[0] = (0, 1 - BANK[0])
        gate = finish(make(ordinary=tuple(altered)))
        self.assertFalse(gate.report()['old_skill_possible'])
        self.assertTrue(all(gate.predict(s) is None for s in range(52, 64)))

    def test_corrupt_witness_refuses_old_skill(self):
        gate = make()
        for i in range(20):
            q = gate.next_query()
            gate.observe(q, BANK[q] ^ int(i == 0))
        self.assertFalse(gate.report()['old_skill_possible'])
        self.assertTrue(all(gate.predict(s) is None for s in range(52, 64)))

    def test_external_drift_signal_fails_closed_not_detected_automatically(self):
        gate = finish(make())
        gate.invalidate()
        self.assertTrue(gate.report()['externally_invalidated'])
        self.assertEqual(gate.next_query(), None)
        self.assertTrue(all(gate.predict(s) is None for s in range(52, 64)))

    def test_incomplete_evidence_cannot_predict(self):
        gate = make()
        with self.assertRaisesRegex(ValueError, 'INCOMPLETE_EVIDENCE'):
            gate.predict(63)
        with self.assertRaisesRegex(ValueError, 'INCOMPLETE_EVIDENCE'):
            gate.report()

    def test_reject_bad_teacher_types_without_spending_budget(self):
        gate = make()
        q = gate.next_query()
        with self.assertRaisesRegex(ValueError, 'INVALID_TEACHER_LABEL'):
            gate.observe(q, True)
        self.assertEqual(len(gate.answers), 0)

    def test_reject_unscheduled_and_duplicate_probe(self):
        gate = make()
        q = gate.next_query()
        with self.assertRaisesRegex(ValueError, 'UNSCHEDULED_OR_STALE_PROBE'):
            gate.observe((q + 1) % 64, BANK[(q + 1) % 64])
        gate.observe(q, BANK[q])
        with self.assertRaisesRegex(ValueError, 'UNSCHEDULED_OR_STALE_PROBE'):
            gate.observe(q, BANK[q])

    def test_reject_leakage_in_pool_or_ordinary(self):
        with self.assertRaisesRegex(ValueError, 'INVALID_WITNESS_POOL'):
            BlindReuse(BANK, ORDINARY, tuple(range(11, 51)), policy='blind_active', seed=1)
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_ORDINARY_INPUT'):
            BlindReuse(BANK, tuple([ORDINARY[0]]*12), POOL, policy='blind_active', seed=1)

    def test_reject_invalid_bank_and_bool_states(self):
        with self.assertRaisesRegex(ValueError, 'INVALID_NEURAL_BANK'):
            BlindReuse(tuple([True]*64), ORDINARY, POOL, policy='blind_active', seed=1)
        gate = finish(make())
        with self.assertRaisesRegex(ValueError, 'INVALID_REQUEST_STATE'):
            gate.predict(True)

    def test_fixed_policy_not_conditioned_on_real_teacher_answers(self):
        a, b = make('blind_fixed'), make('blind_fixed')
        for i in range(20):
            self.assertEqual(a.next_query(), b.next_query())
            q = a.next_query()
            a.observe(q, BANK[q])
            b.observe(q, 1 - BANK[q])

    def test_bank_never_mutated_and_fingerprint_stable(self):
        bank = list(BANK)
        gate = BlindReuse(bank, ORDINARY, POOL, policy='blind_random', seed=5)
        before = gate.bank_sha256
        finish(gate)
        self.assertEqual(tuple(bank), BANK)
        self.assertEqual(gate.report()['frozen_neural_bank_sha256'], before)


if __name__ == '__main__':
    unittest.main()
