"""Data-boundary tests and developmental-only sensor shift checks."""
from __future__ import annotations
from copy import deepcopy
import unittest

from mentra.intervention_grounding import InterventionGrounder
from mentra.intervention_grounding_study import (
    DEV_SEEDS, HiddenSensorWorld, calibrate, run_seed, split,
)


class GroundingContractTests(unittest.TestCase):
    @staticmethod
    def sample(world, action, n=32):
        m = InterventionGrounder()
        for i in range(n):
            before, after = world.transition(action, i)
            m.observe_transition(action, before, after)
        return m

    def test_decoder_refuses_missing_grounding_and_bad_frames(self):
        m = InterventionGrounder()
        with self.assertRaisesRegex(RuntimeError, 'ACTION_GROUNDING_REQUIRED'):
            m.decode(tuple([tuple([False]*26)]*5))
        with self.assertRaisesRegex(ValueError, 'INVALID_SENSOR_FRAME'):
            m.observe_transition(0, tuple([0]*26), tuple([False]*26))
        with self.assertRaisesRegex(ValueError, 'UNKNOWN_ACTION_ID'):
            m.observe_transition(8, tuple([False]*26), tuple([False]*26))
        with self.assertRaisesRegex(ValueError, 'THREE_OR_FIVE_SENSOR_READS_REQUIRED'):
            full = calibrate(HiddenSensorWorld(DEV_SEEDS[0], 'source'))
            full.decode(tuple([tuple([False]*26)]*4))

    def test_fails_closed_if_intervention_insufficient(self):
        world = HiddenSensorWorld(DEV_SEEDS[0], 'source')
        m = self.sample(world, 0, 27)
        with self.assertRaisesRegex(ValueError, 'INSUFFICIENT_ACTION_EVIDENCE'):
            m.finish()
        self.assertEqual(m.audit()['stored_raw_transition_rows'], 0)

    def test_all_actions_learn_three_disjoint_channels(self):
        m = calibrate(HiddenSensorWorld(DEV_SEEDS[0], 'source'))
        groups = m.finish()
        self.assertEqual(len(groups), 8)
        self.assertEqual(len({j for group in groups for j, _ in group}), 24)
        self.assertTrue(all(len(group) == 3 for group in groups))
        self.assertEqual(m.audit()['scalar_change_counters'], 208)
        self.assertEqual(m.audit()['interventions_per_action'], [32]*8)
        self.assertEqual(m.audit()['selected_sensors'], 24)

    def test_frozen_calibration_rejects_new_updates(self):
        w = HiddenSensorWorld(DEV_SEEDS[0], 'source')
        m = calibrate(w)
        before,after=w.transition(0, 33)
        with self.assertRaisesRegex(RuntimeError, 'CALIBRATION_ALREADY_FROZEN'):
            m.observe_transition(0,before,after)

    def test_snapshot_round_trip_and_tamper(self):
        w = HiddenSensorWorld(DEV_SEEDS[0], 'source')
        a = calibrate(w)
        state=a.snapshot()
        b = InterventionGrounder.from_snapshot(state)
        for k in range(12):
            raw = tuple(bool((k >> i)&1) for i in range(8))
            samples=w.measure(raw, ('roundtrip',k))
            self.assertEqual(a.decode(samples),b.decode(samples))
        bad=deepcopy(state)
        bad['deltas'][0][0]+=1
        with self.assertRaisesRegex(ValueError, 'GROUNDER_SNAPSHOT_TAMPERED'):
            InterventionGrounder.from_snapshot(bad)
        bad2=deepcopy(state)
        bad2['anchors'][0][0][0]=999
        with self.assertRaisesRegex(ValueError, 'GROUNDER_SNAPSHOT_TAMPERED'):
            InterventionGrounder.from_snapshot(bad2)

    def test_layout_randomized_and_inverted_across_rooms(self):
        w1=HiddenSensorWorld(DEV_SEEDS[0],'source')
        w2=HiddenSensorWorld(DEV_SEEDS[0],'new_sensors')
        self.assertNotEqual(w1.mapping,w2.mapping)
        self.assertNotEqual(set(w1.mapping[0]),set(w2.mapping[0]))
        self.assertEqual(len(w1.distractors),2)
        self.assertEqual(len(w2.distractors),2)

    def test_disjoint_latent_splits_and_no_hidden_labels_at_decode(self):
        a,b,c=split(DEV_SEEDS[0]);self.assertEqual((len(a),len(b),len(c)),(80,64,112))
        self.assertEqual(len(set(a+b+c)),256)
        w=HiddenSensorWorld(DEV_SEEDS[0],'new_sensors')
        m=calibrate(w)
        self.assertEqual(len(m.decode(w.measure(c[0], ('unlabeled',0)))),8)

    def test_robust_reading_beats_single_sensor_in_development(self):
        r=run_seed(DEV_SEEDS[0])['metrics']
        self.assertTrue(r['grounded_target_transfer']['mastered'])
        self.assertLess(r['single_channel_decode']['correct'],112)
        self.assertFalse(r['wrong_action_identity']['mastered'])
        self.assertFalse(r['no_target_room_alignment']['mastered'])

    def test_development_seeds_transfer_and_retention(self):
        for seed in DEV_SEEDS:
            result=run_seed(seed)
            self.assertTrue(result['metrics']['grounded_target_transfer']['mastered'])
            self.assertTrue(result['metrics']['grounded_source_retention']['mastered'])
            self.assertEqual(result['actual_costs']['target_supervised_labels'],64)
            self.assertEqual(result['actual_costs']['new_world_supervised_labels'],0)
            self.assertEqual(result['actual_costs']['intervention_transition_pairs'],1024)
            self.assertEqual(result['target_inputs'],['feature:3','concept:source_parity'])
            self.assertFalse(result['metrics']['wrong_action_identity']['mastered'])
            self.assertFalse(result['metrics']['no_target_room_alignment']['mastered'])
            self.assertFalse(result['metrics']['raw_scratch_from_target_labels']['mastered'])

    def test_repeated_readings_reject_non_boolean_and_bad_lengths(self):
        w=HiddenSensorWorld(DEV_SEEDS[0],'source')
        m=calibrate(w)
        frame=tuple(False for _ in range(26))
        with self.assertRaises(ValueError):m.decode((frame,frame))
        with self.assertRaises(ValueError):m.decode((frame,frame,frame,frame))
        with self.assertRaises(ValueError):m.decode((frame,frame,tuple(0 for _ in range(26))))

    def test_before_after_noise_does_not_make_action_label_part_of_frame(self):
        w=HiddenSensorWorld(DEV_SEEDS[0],'source')
        before,after=w.transition(0,0)
        self.assertEqual(len(before),26)
        self.assertTrue(all(type(b) is bool for b in before+after))
        self.assertNotEqual(before,after)


if __name__ == '__main__':
    unittest.main()
