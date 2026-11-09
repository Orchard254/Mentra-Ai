"""V6 deterministic tests. No fresh seeds in this test module."""
import unittest
from mentra.active_system_id import (ACTIONS, LAWS, STATES, MAPPINGS,
    ActiveActionLearner, ActiveRoomTransfer, FrozenActionModel,
    apply_law, to_source, to_target)
from mentra.active_system_id_study import (DEV_SEEDS, CASES, teacher_setup,
    fit_source, physical_transition, run_trial, run_study)


class ActiveSystemIdTests(unittest.TestCase):
    def test_grammar_is_bounded_and_contains_conditional_rules(self):
        self.assertEqual(len(LAWS), 22)
        self.assertEqual(len(MAPPINGS), 48)
        self.assertIn((1, 0, 1), LAWS)

    def test_rule_toggles_expected_bit_only_when_condition_holds(self):
        law = (1, 0, 1)
        self.assertEqual(apply_law(law, 0), 0)
        self.assertEqual(apply_law(law, 1), 3)
        self.assertEqual(apply_law(law, 3), 1)

    def test_state_transform_round_trips_all_mappings(self):
        for mapping in MAPPINGS:
            self.assertEqual({to_source(state, mapping) for state in STATES}, set(STATES))
            for state in STATES:
                self.assertEqual(to_target(to_source(state, mapping), mapping), state)
                self.assertEqual(to_source(to_target(state, mapping), mapping), state)

    def test_source_learning_never_receives_hidden_rule(self):
        laws, _, _ = teacher_setup(DEV_SEEDS[0])
        learner, frozen = fit_source(laws)
        self.assertLess(learner.interventions, 24)
        self.assertEqual(learner.report()['raw_example_histories_saved'], 0)
        for ai, action in enumerate(ACTIONS):
            for state in STATES:
                self.assertEqual(frozen.predict(action, state), apply_law(laws[ai], state))

    def test_invalid_source_observation_rejected_without_mutation(self):
        learner = ActiveActionLearner()
        with self.assertRaisesRegex(ValueError, 'INVALID_THREE_BIT_STATE'):
            learner.observe('action_A', 8, 0)
        with self.assertRaisesRegex(ValueError, 'UNKNOWN_ACTION'):
            learner.observe('nonexistent', 0, 0)
        self.assertEqual(learner.interventions, 0)

    def test_empty_source_version_space_abstains(self):
        # For one state, some single-bit toggles and no-op are possible, but
        # observation changing all three bits violates the one-bit grammar.
        learner = ActiveActionLearner()
        learner.observe('action_A', 0, 7)
        self.assertEqual(learner.report()['status'], 'OUTSIDE_SOURCE_LAW_GRAMMAR')
        self.assertIsNone(learner.predict('action_A', 0))
        self.assertIsNone(learner.freeze())

    def test_source_refuses_duplicate_observation(self):
        learner = ActiveActionLearner()
        learner.observe('action_A', 0, 0)
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_PROBE'):
            learner.observe('action_A', 0, 0)

    def test_source_frozen_version_is_not_mutated_by_room(self):
        laws, mapping, _ = teacher_setup(DEV_SEEDS[0])
        _, source = fit_source(laws)
        fingerprint = source.fingerprint
        room = ActiveRoomTransfer(source)
        while (query := room.next_probe()) is not None:
            a, s = query
            room.observe(a, s, physical_transition(laws, mapping, a, s, 'STABLE_REWIRE', 'calibration'))
        self.assertEqual(source.fingerprint, fingerprint)
        self.assertTrue(room.freeze())
        self.assertEqual(room.report()['status'], 'FUNCTION_IDENTIFIED')

    def test_new_room_predicts_unseen_compositions(self):
        result = run_trial(DEV_SEEDS[0], 'STABLE_REWIRE')
        self.assertEqual((result['two_step_correct'], result['two_step_covered']), (72, 72))
        self.assertTrue(result['source_fingerprint_unchanged'])
        self.assertEqual(result['new_room_external_concept_labels'], 0)

    def test_sensor_orientation_underdetermined_but_effects_usable(self):
        result = run_trial(DEV_SEEDS[0], 'SYMMETRIC_UNIDENTIFIABLE_POLARITY')
        self.assertGreater(result['transfer']['remaining_sensor_mappings'], 1)
        self.assertFalse(result['transfer']['sensor_mapping_unique'])
        self.assertEqual((result['two_step_correct'], result['two_step_covered']), (72, 72))

    def test_renamed_action_detected_or_abstained(self):
        result = run_trial(DEV_SEEDS[0], 'SWAPPED_ACTION_IDS')
        self.assertEqual(result['transfer']['status'], 'NO_COMPATIBLE_SENSOR_REMAP')
        self.assertEqual(result['two_step_covered'], 0)

    def test_new_dynamics_trigger_independent_audit(self):
        result = run_trial(DEV_SEEDS[0], 'CHANGED_ACTION_DYNAMICS')
        self.assertEqual(result['transfer']['status'], 'INDEPENDENT_AUDIT_CONTRADICTION')
        self.assertEqual(result['one_step_covered'], 0)

    def test_delayed_rewire_is_critical_failure_not_robustness(self):
        result = run_trial(DEV_SEEDS[0], 'POST_CALIBRATION_REWIRE')
        self.assertEqual(result['transfer']['status'], 'FUNCTION_IDENTIFIED')
        self.assertLess(result['two_step_correct'], result['two_step_covered'])

    def test_audit_must_be_disjoint_from_training(self):
        laws, mapping, _ = teacher_setup(DEV_SEEDS[0])
        _, source = fit_source(laws)
        room = ActiveRoomTransfer(source)
        first = room.next_probe()
        a, s = first
        room.observe(a, s, physical_transition(laws, mapping, a, s, 'STABLE_REWIRE', 'calibration'))
        while (query := room.next_probe()) is not None:
            act, st = query
            room.observe(act, st, physical_transition(laws, mapping, act, st, 'STABLE_REWIRE', 'calibration'))
        room.freeze()
        with self.assertRaisesRegex(ValueError, 'AUDIT_MUST_BE_HELD_ASIDE'):
            room.verify_audit(a, s, 0)

    def test_audit_conflict_revokes_all_predictions(self):
        laws, mapping, _ = teacher_setup(DEV_SEEDS[0])
        _, source = fit_source(laws)
        room = ActiveRoomTransfer(source)
        while (query := room.next_probe()) is not None:
            a, s = query
            room.observe(a, s, physical_transition(laws, mapping, a, s, 'STABLE_REWIRE', 'calibration'))
        room.freeze()
        heldaside = next((a, st) for a in ACTIONS for st in STATES if (a, st) not in room._seen)
        a, st = heldaside
        self.assertFalse(room.verify_audit(a, st, room.predict(a, st) ^ 1))
        self.assertEqual(room.report()['status'], 'INDEPENDENT_AUDIT_CONTRADICTION')
        self.assertIsNone(room.predict(a, st))
        self.assertIsNone(room.predict_sequence(('action_A', 'action_B'), st))

    def test_audit_bad_type_rejected_without_cost(self):
        _, source = fit_source(teacher_setup(DEV_SEEDS[0])[0])
        room = ActiveRoomTransfer(source)
        with self.assertRaisesRegex(ValueError, 'AUDIT_REQUIRES_SEALED'):
            room.verify_audit('action_A', 0, 0)
        self.assertEqual(room.report()['action_cost'], 0)

    def test_invalid_action_sequence_refused(self):
        _, source = fit_source(teacher_setup(DEV_SEEDS[0])[0])
        room = ActiveRoomTransfer(source)
        with self.assertRaisesRegex(ValueError, 'INVALID_ACTION_SEQUENCE'):
            room.predict_sequence(('unknown',), 0)

    def test_three_development_seeds_all_conditions(self):
        result = run_study(DEV_SEEDS)
        self.assertEqual(len(result['trials']), 3 * len(CASES))
        for trial in result['trials']:
            self.assertTrue(trial['source_fingerprint_unchanged'])
            self.assertEqual(trial['source']['raw_example_histories_saved'], 0)
            self.assertEqual(trial['transfer']['raw_example_histories_saved'], 0)
            self.assertLessEqual(trial['transfer']['interventions'], 24)
            if trial['case'] in ('STABLE_REWIRE', 'SYMMETRIC_UNIDENTIFIABLE_POLARITY'):
                self.assertEqual((trial['two_step_correct'], trial['two_step_covered']), (72, 72))


if __name__ == '__main__':
    unittest.main()
