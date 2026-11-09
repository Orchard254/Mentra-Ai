"""V13 development tests; deliberately excludes reserved fresh evaluation seeds."""
from __future__ import annotations
import unittest
from mentra.active_system_id import STATES, LAW_TABLES, FrozenActionModel, apply_law
from mentra.active_system_id_study import fit_source
from mentra.action_meaning import (AnonymousActionLearner, PORTS, _table_for,
                                   build_library)
from mentra.action_meaning_study import (DEV_SEEDS, CASES, POLICIES, setup,
                                        run_trial, run_study, physical_outcome)


def make_source(seed=DEV_SEEDS[0]):
    laws, mapping = setup(seed)
    _, source = fit_source(laws)
    return source, mapping


class ActionMeaningTests(unittest.TestCase):
    def test_library_has_new_composed_effects_not_in_old_grammar(self):
        source, _ = make_source()
        funcs, tags = build_library(source)
        self.assertIn(_table_for(3, 0, 0), funcs)
        self.assertNotIn(_table_for(3, 0, 0), LAW_TABLES)
        self.assertIn(_table_for(4, 3, 3), funcs)
        self.assertNotIn(_table_for(4, 3, 3), LAW_TABLES)
        self.assertIn('COMPOSED_XOR:3', tags[_table_for(3, 0, 0)])

    def test_frozen_prior_is_required(self):
        with self.assertRaisesRegex(ValueError, 'FROZEN_SOURCE_REQUIRED'):
            AnonymousActionLearner(None, policy='active', seed=1)

    def test_unknown_policy_rejected(self):
        source, _ = make_source()
        with self.assertRaisesRegex(ValueError, 'INVALID_PROBE_POLICY'):
            AnonymousActionLearner(source, policy='oracle', seed=1)

    def test_strict_seed_and_budget_validation(self):
        source, _ = make_source()
        with self.assertRaisesRegex(ValueError, 'INVALID_SEED'):
            AnonymousActionLearner(source, policy='active', seed=True)
        for bad in (0, 7, True):
            with self.assertRaisesRegex(ValueError, 'INVALID_PROBE_BUDGET'):
                AnonymousActionLearner(source, policy='active', seed=1,
                                       budget_per_port=bad)

    def test_invalid_observation_does_not_charge(self):
        source, _ = make_source()
        student = AnonymousActionLearner(source, policy='active', seed=1)
        with self.assertRaisesRegex(ValueError, 'UNKNOWN_ACTION_PORT'):
            student.observe('fake_port', 0, 1)
        with self.assertRaisesRegex(ValueError, 'INVALID_THREE_BIT_STATE'):
            student.observe(PORTS[0], 0, 8)
        self.assertEqual(student.report()['calibration_actions'], 0)

    def test_duplicate_probe_rejected(self):
        source, _ = make_source()
        student = AnonymousActionLearner(source, policy='active', seed=1)
        student.observe(PORTS[0], 0, 1)
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_OR_OVER_BUDGET_PROBE'):
            student.observe(PORTS[0], 0, 1)
        self.assertEqual(student.report()['calibration_actions'], 1)

    def test_cannot_append_after_seal(self):
        source, _ = make_source()
        student = AnonymousActionLearner(source, policy='active', seed=1)
        student.seal()
        with self.assertRaisesRegex(ValueError, 'CALIBRATION_SEALED'):
            student.observe(PORTS[0], 0, 1)
        with self.assertRaisesRegex(ValueError, 'ALREADY_SEALED'):
            student.seal()

    def test_audit_refuses_unplanned_input_or_early_audit(self):
        source, _ = make_source()
        student = AnonymousActionLearner(source, policy='active', seed=1)
        with self.assertRaisesRegex(ValueError, 'AUDIT_REQUIRES_SEAL'):
            student.audit(PORTS[0], 0, 0, 0)
        student.seal()
        student.audit_queries()
        with self.assertRaisesRegex(ValueError, 'UNSCHEDULED_AUDIT'):
            student.audit(PORTS[0], 0, 0, 0)

    def test_audit_does_not_fit_its_own_answers(self):
        source, mapping = make_source()
        student = AnonymousActionLearner(source, policy='active', seed=1)
        while (q := student.next_query()) is not None:
            port, state = q
            student.observe(port, state,
                source.signature[mapping[PORTS.index(port)]][state])
        student.seal()
        audits = student.audit_queries()
        self.assertEqual(len(audits), 6)
        before = student.report()['ports']['port_0']['compatible_models']
        port, state, ctx = audits[0]
        good = source.signature[mapping[PORTS.index(port)]][state]
        self.assertTrue(student.audit(port, state, ctx, good))
        self.assertEqual(student.report()['ports']['port_0']['compatible_models'], before)

    def test_bad_audit_quarantines_port_and_preserves_other_knowledge(self):
        source, mapping = make_source()
        student = AnonymousActionLearner(source, policy='active', seed=1)
        while (q := student.next_query()) is not None:
            port, state = q
            student.observe(port, state,
                source.signature[mapping[PORTS.index(port)]][state])
        student.seal()
        for port, state, ctx in student.audit_queries():
            if student.report()['ports'][port]['status'] != 'AWAITING_TWO_AUDITS':
                continue
            correct = source.signature[mapping[PORTS.index(port)]][state]
            student.audit(port, state, ctx, correct ^ 1 if port == 'port_1' else correct)
        self.assertEqual(student.report()['ports']['port_1']['status'],
                         'INDEPENDENT_AUDIT_CONFLICT')
        self.assertIsNone(student.predict('port_1', 0))
        self.assertIsNone(student.predict_sequence(('port_0','port_1'),0))
        self.assertIsNotNone(student.predict('port_0',0))
        self.assertEqual(student.report()['raw_ordered_example_histories_saved'],0)

    def test_new_room_source_action_names_not_supplied_to_student(self):
        r = run_trial(DEV_SEEDS[0], 'UNKNOWN_PERMUTATION', 'active')
        self.assertEqual((r['two_correct'],r['two_covered']),(72,72))
        self.assertEqual(r['teacher_only_source_alias_matches'], 3)
        self.assertTrue(r['learner']['source_fingerprint_unchanged'])
        self.assertFalse(r['learner']['absolute_actuator_identity_authenticated'])

    def test_composed_two_bit_flip_learned(self):
        r = run_trial(DEV_SEEDS[0], 'NOVEL_MULTIBIT_EFFECT', 'active')
        self.assertEqual((r['two_correct'],r['two_covered']),(72,72))
        self.assertTrue(r['learner']['ports']['port_1']['requires_expanded_grammar'])
        self.assertEqual(r['learner']['ports']['port_1']['inferred_effect_description'],
                         'COMPOSED_XOR:3')

    def test_two_feature_guard_learned(self):
        r = run_trial(DEV_SEEDS[0], 'NOVEL_CONJUNCTION', 'active')
        self.assertEqual((r['two_correct'],r['two_covered']),(72,72))
        self.assertEqual(r['learner']['ports']['port_1']['inferred_effect_description'],
                         'TWO_FACTOR_CONJUNCTION:3:3:2')

    def test_duplicate_functional_ports_not_unique_physical_id(self):
        r = run_trial(DEV_SEEDS[0], 'DUPLICATE_EFFECT', 'active')
        self.assertEqual((r['two_correct'],r['two_covered']),(72,72))
        self.assertIn(('port_0','port_1'),
                      [tuple(p) for p in r['learner']['functionally_equivalent_port_pairs']])
        self.assertFalse(r['learner']['absolute_actuator_identity_authenticated'])

    def test_context_shift_causes_withholding(self):
        r = run_trial(DEV_SEEDS[0], 'CONTEXT_DEPENDENT','active')
        self.assertEqual((r['two_correct'],r['two_covered']),(32,32))
        self.assertEqual(r['learner']['ports']['port_1']['status'],
                         'INDEPENDENT_AUDIT_CONFLICT')

    def test_out_of_grammar_abstains_on_unknown_port(self):
        r = run_trial(DEV_SEEDS[0], 'OUTSIDE_GRAMMAR_PARITY','active')
        self.assertEqual((r['two_correct'],r['two_covered']),(32,32))
        self.assertIn(r['learner']['ports']['port_1']['status'],
                      ('OUTSIDE_BOUNDED_GRAMMAR','AMBIGUOUS_FUNCTION_ABSTAIN'))

    def test_false_calibration_causes_confident_error(self):
        r = run_trial(DEV_SEEDS[0], 'COHERENT_FALSE_FEEDBACK','active')
        self.assertEqual(r['two_covered'],72)
        self.assertGreater(r['two_wrong'],0)
        self.assertFalse(r['learner']['sensor_truth_authenticated'])

    def test_post_audit_swap_causes_confident_error(self):
        r = run_trial(DEV_SEEDS[0], 'POST_AUDIT_PORT_SWAP','active')
        self.assertEqual(r['two_covered'],72)
        self.assertGreater(r['two_wrong'],0)

    def test_both_probe_policies_use_identical_budget_healthy(self):
        a=run_trial(DEV_SEEDS[0], 'UNKNOWN_PERMUTATION','active')
        b=run_trial(DEV_SEEDS[0], 'UNKNOWN_PERMUTATION','random')
        self.assertEqual((a['calibration_actions'],b['calibration_actions']),(15,15))
        self.assertEqual((a['audit_actions'],b['audit_actions']),(6,6))

    def test_learner_does_not_return_unreviewed_guess(self):
        source, _ = make_source()
        student = AnonymousActionLearner(source,policy='active',seed=1)
        self.assertIsNone(student.predict(PORTS[0],0))
        self.assertIsNone(student.predict_sequence((PORTS[0],),0))
        with self.assertRaisesRegex(ValueError, 'INVALID_ACTION_SEQUENCE'):
            student.predict_sequence(('unknown',), 0)

    def test_development_matrix_complete_with_all_negative_controls(self):
        r=run_study(DEV_SEEDS)
        self.assertEqual(len(r['records']),3*len(CASES)*len(POLICIES))
        self.assertTrue(all(x['frozen_source_unchanged'] and
                            x['old_example_history_replayed']==0 for x in r['records']))
        self.assertTrue(all(x['two_covered']<=72 and x['two_correct']<=x['two_covered']
                            for x in r['records']))


if __name__=='__main__':unittest.main()
