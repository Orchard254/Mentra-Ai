"""V2 exploratory one-retry controls, including refusal of ambiguous evidence."""
import unittest
from mentra.adaptive_evidence import AdaptiveEvidenceDiagnosis, VoteEvidence
from mentra.joint_fault_diagnosis import reliable_vote
from mentra.adaptive_evidence_study import (
    DEV_SEEDS, FRESH_SEEDS, partition, prior_portfolio, run_pair, teacher_packet
)


class PacketTests(unittest.TestCase):
    def test_vote_evidence_is_explicit_not_fake_unanimity(self):
        first=(True,)*5+(False,)*4
        extra=(True,)*8+(False,)
        self.assertIsNone(reliable_vote(first).value)
        self.assertEqual(VoteEvidence(first,extra).first,first)
        self.assertEqual(VoteEvidence(first,extra).additional,extra)

    def test_identical_first_nine_responses_between_arms(self):
        state=(False,True,False,True,False,True,False,True)
        base=teacher_packet(13781,'NOISE_ONLY','target_query',state,True,'fixed9')
        alternate=teacher_packet(13781,'NOISE_ONLY','target_query',state,True,'adaptive9plus9')
        self.assertEqual(base,alternate.first)
        if alternate.additional is not None:self.assertIsNone(reliable_vote(base).value)

    def test_adaptive_does_not_request_extra_when_unnecessary(self):
        packet=teacher_packet(13781,'CLEAN','parent',(False,)*8,False,'adaptive9plus9')
        self.assertIsNone(packet.additional)

    def test_second_round_has_fresh_deterministic_noise(self):
        state=(False,True,False,False,True,False,False,True)
        a=teacher_packet(13781,'NOISE_ONLY','target_query',state,True,'adaptive9plus9')
        b=teacher_packet(13781,'NOISE_ONLY','target_query',state,True,'adaptive9plus9')
        self.assertEqual(a,b)
        if a.additional is not None:self.assertEqual(len(a.additional),9)

    def test_new_seed_partition_is_disjoint(self):
        for seed in DEV_SEEDS:
            parts=partition(seed)
            self.assertEqual(tuple(len(x) for x in parts),(8,80,64,48,2,54))
            self.assertEqual(len(set(y for x in parts for y in x)),256)
        with self.assertRaises(ValueError):partition(13602)


class AdaptivePairedDevTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results={c:run_pair(13781,c) for c in ('BOTH','NOISE_ONLY','CLEAN')}

    def test_old_model_fingerprints_stay_identical(self):
        self.assertTrue(all(x['frozen_old_knowledge_unchanged'] for x in self.results.values()))

    def test_ambiguous_no_change_requires_extra_evidence_and_is_resolved(self):
        item=self.results['NOISE_ONLY']['arms']
        self.assertEqual(item['fixed9']['target']['covered'],0)
        self.assertEqual(item['adaptive9plus9']['target']['correct'],54)
        self.assertEqual(item['adaptive9plus9']['target']['covered'],54)
        self.assertGreater(item['adaptive9plus9']['diagnosis']['additional_nine_response_rounds'],0)
        self.assertEqual(item['adaptive9plus9']['status'],'NOISY_FEEDBACK_ONLY')

    def test_no_extra_sensing_in_clean_case(self):
        item=self.results['CLEAN']['arms']
        self.assertEqual(item['adaptive9plus9']['diagnosis']['additional_nine_response_rounds'],0)
        self.assertEqual(item['fixed9']['diagnosis']['teacher_responses'],item['adaptive9plus9']['diagnosis']['teacher_responses'])

    def test_both_sensor_and_concept_repair_retains_sources(self):
        item=self.results['BOTH']['arms']['adaptive9plus9']
        self.assertEqual(item['status'],'SENSORS_AND_CONCEPT_UPDATED')
        self.assertEqual(item['target']['correct'],54)
        self.assertEqual(item['parent']['correct'],54)
        self.assertEqual(item['sibling']['correct'],54)
        self.assertEqual(item['descendant_exposed'],0)

    def test_cost_delta_is_nine_per_retry_at_matched_queries(self):
        for case in self.results.values():
            adaptive=case['arms']['adaptive9plus9']['diagnosis']
            self.assertEqual(adaptive['additional_teacher_responses'],9*adaptive['additional_nine_response_rounds'])
            self.assertEqual(adaptive['teacher_responses'],9*adaptive['teacher_questions']+adaptive['additional_teacher_responses'])
            self.assertEqual(adaptive['stored_raw_examples'],0)


if __name__=='__main__':unittest.main()
