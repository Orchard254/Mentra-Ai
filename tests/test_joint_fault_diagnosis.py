"""Local synthetic fault-diagnosis tests, never a semantic understanding claim."""
import unittest

from mentra.joint_fault_diagnosis import JointFaultDiagnosis, reliable_vote
from mentra.joint_fault_study import (
    CONDITIONS, partition, prior_portfolio, run_seed, teacher_votes,
)
from mentra.intervention_grounding_study import HiddenSensorWorld
from mentra.intervention_grounding import InterventionGrounder


class VoteTests(unittest.TestCase):
    def test_robust_majority_corrects_sparse_wrong_labels(self):
        self.assertEqual(reliable_vote((True,)*6+(False,)*3).value,True)
        self.assertEqual(reliable_vote((False,)*7+(True,)*2).value,False)

    def test_ambiguous_vote_fails_closed(self):
        self.assertIsNone(reliable_vote((True,)*4+(False,)*5).value)
        self.assertIsNone(reliable_vote((True,)*5+(False,)*4).value)

    def test_invalid_vote_count_and_type_rejected(self):
        for votes in ((True,)*8,(True,)*8+(1,),(False,)*10, [True]*9):
            with self.assertRaises(ValueError):reliable_vote(votes)

    def test_repeated_noise_is_reproducible(self):
        state=(False,)*8
        a=teacher_votes(13501,'NOISE_ONLY','test',state,False)
        self.assertEqual(a,teacher_votes(13501,'NOISE_ONLY','test',state,False))
        self.assertEqual(len(a),9)
        self.assertTrue(all(type(v) is bool for v in a))


class JointFaultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs={mode:run_seed(13501,mode) for mode in CONDITIONS}

    def test_all_predefined_modes_fit_dev_holdout(self):
        for mode,result in self.runs.items():
            with self.subTest(mode=mode):
                self.assertEqual(result['target'],{'correct':54,'covered':54,'n':54,'mastered':True})

    def test_sensor_rewire_detection_independent_of_target_change(self):
        for mode in ('SENSOR_ONLY','BOTH'):
            self.assertTrue(self.runs[mode]['diagnosis']['sensor_mapping_changed'])
        for mode in ('RULE_ONLY','NOISE_ONLY','CLEAN'):
            self.assertFalse(self.runs[mode]['diagnosis']['sensor_mapping_changed'])

    def test_concept_drift_requires_new_version(self):
        for mode in ('RULE_ONLY','BOTH'):
            self.assertTrue(self.runs[mode]['diagnosis']['target_learner']['accepted'])
            self.assertEqual(self.runs[mode]['descendant_predictions_exposed'],0)
        for mode in ('SENSOR_ONLY','NOISE_ONLY','CLEAN'):
            self.assertTrue(self.runs[mode]['diagnosis']['target_learner']['old_version_revalidated_within_grammar'])

    def test_noisy_teacher_without_drift_does_not_force_revision(self):
        report=self.runs['NOISE_ONLY']['diagnosis']
        self.assertEqual(report['status'],'NOISY_FEEDBACK_ONLY')
        self.assertGreater(report['contradictory_teacher_votes'],0)
        self.assertFalse(report['target_learner']['stale_old_target_detected'])

    def test_old_parent_sibling_and_models_unchanged(self):
        for result in self.runs.values():
            self.assertTrue(result['immutable_old_model_snapshots'])
            self.assertEqual(result['source_retention']['correct'],54)
            self.assertEqual(result['sibling_retention']['correct'],54)
            self.assertEqual(result['descendant_predictions_exposed'],0)

    def test_observation_and_label_cost_is_explicit(self):
        for result in self.runs.values():
            costs=result['actual_costs'];guard=result['diagnosis']
            self.assertEqual(costs['previous_source_and_concepts_labels'],272)
            self.assertEqual(costs['new_room_unlabelled_transition_pairs'],256)
            self.assertEqual(costs['reference_unlabelled_transition_pairs'],256)
            self.assertEqual(costs['new_room_teacher_response_bits'],9*guard['teacher_questions'])
            self.assertEqual(costs['source_and_target_labels_from_heldout_used_for_training'],0)
            self.assertEqual(guard['stored_raw_examples'],0)
            self.assertGreater(guard['physical_probe_action_activations'],0)

    def test_scrambled_intervention_names_block_incorrect_sensor_alignment(self):
        result=run_seed(13501,'BOTH',scramble=True)
        self.assertEqual(result['diagnosis']['status'],'SENSOR_DECODING_CONTRADICTS_REQUESTED_ACTION')
        self.assertEqual(result['target']['covered'],0)

    def test_insufficient_calibration_abstains(self):
        result=run_seed(13501,'RULE_ONLY',short_calibration=True)
        self.assertEqual(result['diagnosis']['status'],'SENSOR_GROUNDING_UNRESOLVED')
        self.assertEqual(result['actual_costs']['new_room_teacher_response_bits'],0)
        self.assertEqual(result['target']['covered'],0)

    def test_correlated_teacher_fraud_requires_independent_audit(self):
        fail=run_seed(13501,'BOTH',correlated=True,independent_audit=True)
        self.assertEqual(fail['diagnosis']['status'],'REVISED_CONCEPT_FAILED_AUDIT')
        self.assertEqual(fail['target']['covered'],0)
        unsafe=run_seed(13501,'BOTH',correlated=True,independent_audit=False)
        self.assertEqual(unsafe['target'],{'correct':0,'covered':54,'n':54,'mastered':False})
        self.assertEqual(unsafe['diagnosis']['status'],'SENSORS_AND_CONCEPT_UPDATED')

    def test_all_partitions_are_disjoint(self):
        parts=partition(13501)
        self.assertEqual(tuple(map(len,parts)),(8,80,64,48,2,54))
        self.assertEqual(len(set(x for group in parts for x in group)),256)

    def test_unverified_sources_not_exposed(self):
        from mentra.intervention_grounding_study import FEATURES
        old,parts=prior_portfolio(13501)
        g=InterventionGrounder()
        w=HiddenSensorWorld(13501,'ref_13501_test')
        for action in range(8):
            for i in range(32):
                before,after=w.transition(action,i)
                g.observe_transition(action,before,after)
        g.finish()
        parent,sibling,stale,child=old
        ctrl=JointFaultDiagnosis(g,(parent,sibling),stale,(child,),
            {parent.name:(),sibling.name:(parent.name,),stale.name:(parent.name,),child.name:(stale.name,)},parts[3],parts[4])
        self.assertIsNone(ctrl.next_question())
        self.assertIsNone(ctrl.predict(stale.name,w.measure(parts[5][0],('test',0))))
        self.assertEqual(ctrl.report()['status'],'NEEDS_SENSOR_GROUNDING')


if __name__=='__main__':unittest.main()
