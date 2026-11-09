"""Contract tests for bounded active semantic identification, not sealed science."""
import unittest

from mentra.active_semantic_probes import (
    ActiveSemanticProbeRepair,bits,public_probe_pool,Query,MAX_LABELS
)
from mentra.active_semantic_probe_study import (
    DEV_SEEDS,FullyPermutedWorld,split,run_seed,latent_from_observed,
)


class Toy:
    features=tuple(range(8))
    def __init__(self,fn,name): self.fn=fn;self.fingerprint=name
    def predict(self,features):return bool(self.fn(features))
    def verify_unchanged(self):pass


def concepts():
    return (Toy(lambda x:x[0]^x[1]^x[2],'source'),
            Toy(lambda x:x[0]^x[1]^x[2]^x[3],'target'))


def complete(model,world_map):
    history=[]
    for _ in range(MAX_LABELS):
        if model.verified():break
        q=model.next_question()
        if q is None:break
        state=latent_from_observed(q.mask,world_map)
        answer=model._concepts[q.concept_index].predict(state)
        model.observe(q,answer)
        history.append((q.mask,q.concept_index,answer))
    return history


class ActiveProbeContracts(unittest.TestCase):
    def test_fixed_pool_and_query_types_are_valid(self):
        pool=public_probe_pool()
        self.assertEqual(len(pool),48)
        self.assertEqual(len(set(pool)),48)
        self.assertEqual(sum(x.bit_count()==1 for x in pool),8)
        self.assertEqual(sum(x.bit_count()==2 for x in pool),28)
        self.assertEqual(sum(x.bit_count()==3 for x in pool),12)
        for invalid in (-1,256,True,1.3):
            with self.assertRaises(ValueError):bits(invalid)

    def test_active_functional_agreement_without_unique_action_identity(self):
        mapping=(3,4,5,6,7,0,1,2)
        agent=ActiveSemanticProbeRepair(concepts())
        probes=complete(agent,mapping)
        self.assertLessEqual(len(probes),10)
        self.assertEqual(agent.report()['remaining_action_mappings'],144)
        self.assertTrue(agent.verified())
        self.assertEqual(agent.report()['previous_probe_answers_saved'],0)
        self.assertEqual(agent.report()['transient_queried_probe_ids'],len(probes))
        self.assertEqual(len(agent.transcript_digest()),64)
        for mask in range(256):
            observed=bits(mask)
            actual=latent_from_observed(mask,mapping)
            for i,c in enumerate(concepts()):
                self.assertEqual(agent.predict(observed,i),c.predict(actual))

    def test_two_independent_challenges_are_charged_and_pass(self):
        agent=ActiveSemanticProbeRepair(concepts())
        mapping=(1,7,0,6,2,3,5,4)
        complete(agent,mapping)
        questions=agent.audit_questions()
        self.assertEqual(len(questions),2)
        self.assertEqual({c for m,c in questions},{0,1})
        self.assertNotIn(questions[0],agent._seen)
        for mask,i in questions:
            truth=concepts()[i].predict(latent_from_observed(mask,mapping))
            self.assertTrue(agent.audit_observe(mask,i,truth))
        self.assertTrue(agent.report()['independent_audit_passed'])
        self.assertEqual(agent.report()['audit_labels_used'],2)
        with self.assertRaises(ValueError):agent.audit_observe(questions[0][0],questions[0][1],True)

    def test_adversarial_audit_response_revokes_transfer(self):
        mapping=tuple(range(8))
        agent=ActiveSemanticProbeRepair(concepts())
        complete(agent,mapping)
        mask,i=agent.audit_questions()[0]
        true=concepts()[i].predict(latent_from_observed(mask,mapping))
        self.assertFalse(agent.audit_observe(mask,i,not true))
        self.assertEqual(agent.report()['status'],'CONTRADICTION')
        self.assertFalse(agent.verified())
        self.assertIsNone(agent.predict(bits(mask),i))

    def test_unsupported_three_factor_and_abstains_without_false_certificate(self):
        # Three-way conjunction on factors 5,6,7: no matching triple in
        # preregistered candidate probe pool. A superficially plausible
        # all-negative probe stream must NOT certify its meaning.
        agent=ActiveSemanticProbeRepair((Toy(lambda x:x[5] and x[6] and x[7],'and3'),))
        complete(agent,tuple(range(8)))
        self.assertFalse(agent.verified())
        self.assertEqual(agent.next_question(),None)
        self.assertEqual(agent.report()['status'],'UNIDENTIFIABLE_WITH_AVAILABLE_PROBES')
        self.assertTrue(any(agent.predict(bits(mask),0) is None for mask in range(256)))

    def test_refuses_stale_or_unsolicited_or_nonboolean_questions(self):
        a=ActiveSemanticProbeRepair(concepts())
        q=a.next_question()
        with self.assertRaises(ValueError):a.observe(q,1)
        with self.assertRaises(ValueError):a.observe(Query(255,0,10,10),True)
        with self.assertRaises(ValueError):a.observe(Query(128,0,10,10),True)
        a.observe(q,False)
        with self.assertRaises(ValueError):a.observe(q,True)

    def test_source_mutation_revokes_frozen_identity(self):
        class Mutable(Toy):
            pass
        c=Mutable(lambda x:x[0],'original')
        a=ActiveSemanticProbeRepair((c,))
        c.fingerprint='tampered'
        with self.assertRaises(RuntimeError):a.next_question()

    def test_probes_training_evaluation_and_active_room_are_disjoint(self):
        for seed in DEV_SEEDS:
            room=FullyPermutedWorld(seed,'active_new')
            a,b,test=split(seed,room.observed_to_physical)
            pool={latent_from_observed(mask,room.observed_to_physical)
                  for mask in public_probe_pool()}
            self.assertEqual((len(a),len(b),len(test),len(pool)),(80,64,64,48))
            self.assertFalse(set(test)&pool)
            self.assertFalse(set(a+b)&pool)
            self.assertEqual(len(set(a+b+test)|pool),256)

    def test_three_development_seeds_all_policies_accounted_for(self):
        for seed in DEV_SEEDS:
            result=run_seed(seed)
            self.assertEqual(result['status'],'COMPLETE')
            self.assertTrue(result['frozen_knowledge_unchanged'])
            a=result['query_costs']['active']
            self.assertLessEqual(a['labels'],12)
            self.assertTrue(a['audit_passed'])
            self.assertEqual(a['audit_labels'],2)
            self.assertEqual(a['interventions'],
                             a['selection_interventions']+a['audit_interventions'])
            self.assertEqual(a['audit_interventions'],
                             sum(row[0].bit_count() for row in a['audit_trace']))
            self.assertTrue(a['whole_domain_equivalent'])
            self.assertEqual(a['candidate_count'],144)
            self.assertEqual(result['results']['active']['target']['correct'],64)
            self.assertEqual(result['results']['active']['retained_source']['correct'],64)
            self.assertEqual(result['query_costs']['passive16']['labels'],16)
            self.assertEqual(result['query_costs']['random8']['labels'],8)
            self.assertEqual(result['query_costs']['random16']['labels'],16)


if __name__=='__main__':unittest.main()
