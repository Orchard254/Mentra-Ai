"""CPU-only pretraining concept-revision correctness and failure boundaries."""
import unittest
from mentra.concept_revision import ConceptRevision,SafeConceptRegistry,DOMAIN
from mentra.concept_revision_study import train_prior, anchor_cases,split,new_teacher,source_teacher,sibling_teacher


class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.objects,cls.partition=train_prior(12601)

    def new(self):
        parent,sibling,stale,child=self.objects
        anchors,a,b,pool,audit,test=self.partition
        rev=ConceptRevision((parent,sibling),stale,(child.name,),pool,audit)
        graph={parent.name:(),sibling.name:(parent.name,),stale.name:(parent.name,),child.name:(stale.name,)}
        registry=SafeConceptRegistry(rev,(child,),graph)
        return rev,registry

    def verified(self):
        rev,registry=self.new()
        anchor=anchor_cases()
        self.assertTrue(rev.verify_anchors(tuple((source_teacher(x),sibling_teacher(x)) for x in anchor),anchor))
        return rev,registry

    def complete(self):
        rev,graph=self.verified()
        for _ in range(24):
            q=rev.question()
            if q is None:break
            rev.observe(q,new_teacher(q.state))
        for x in self.partition[4]:rev.audit(x,new_teacher(x))
        return rev,graph

    def test_preread_never_exposes_unverified_sources(self):
        rev,graph=self.new()
        self.assertIsNone(graph.predict(self.objects[0].name,DOMAIN[0]))
        self.assertEqual(rev.report()['new_target_query_labels'],0)

    def test_requires_anchor_verification_first(self):
        rev,_=self.new()
        self.assertIsNone(rev.question())
        with self.assertRaises(RuntimeError):rev.observe(None,True)

    def test_immutable_parent_and_sibling_available_after_anchor(self):
        rev,graph=self.verified()
        self.assertEqual(graph.predict(self.objects[0].name,DOMAIN[83]),source_teacher(DOMAIN[83]))
        self.assertEqual(graph.predict(self.objects[1].name,DOMAIN[83]),sibling_teacher(DOMAIN[83]))
        self.assertIsNone(graph.predict(self.objects[2].name,DOMAIN[83]))

    def test_safe_prediction_of_stale_target_is_quarantined(self):
        rev,graph=self.verified()
        while not rev._stale_detected:
            q=rev.question();self.assertIsNotNone(q)
            rev.observe(q,new_teacher(q.state))
        self.assertEqual(graph.status(self.objects[2].name),'QUARANTINED_OLD_VERSION')
        self.assertIsNone(graph.predict(self.objects[2].name,DOMAIN[41]))
        self.assertIsNone(graph.predict(self.objects[3].name,DOMAIN[41]))
        self.assertEqual(graph.status(self.objects[3].name),'TAINTED_DESCENDANT_REQUIRES_OWN_RELEARNING')

    def test_revision_finds_new_rule_and_does_not_reactivate_descendant(self):
        rev,graph=self.complete()
        self.assertTrue(rev.accepted)
        self.assertEqual(rev.definition()['accompanying_feature'],3)
        self.assertEqual(rev.definition()['boolean_truth_table'],'1110')
        self.assertTrue(all(graph.predict(self.objects[2].name,x)==new_teacher(x) for x in DOMAIN))
        self.assertIsNone(graph.predict(self.objects[3].name,DOMAIN[67]))
        self.assertTrue(all(graph.predict(self.objects[0].name,x)==source_teacher(x) for x in DOMAIN))

    def test_no_change_can_revalidate_old_but_not_unverified_descendant(self):
        rev,graph=self.verified()
        from mentra.intervention_grounding_study import target_teacher
        for _ in range(24):
            q=rev.question()
            if q is None:break
            rev.observe(q,target_teacher(q.state))
        for x in self.partition[4]:rev.audit(x,target_teacher(x))
        self.assertTrue(rev.revalidated_old)
        self.assertFalse(rev.accepted)
        self.assertEqual(graph.status(self.objects[2].name),'ACTIVE_REVALIDATED_OLD_VERSION')
        self.assertIsNone(graph.predict(self.objects[3].name,DOMAIN[11]))
        self.assertTrue(all(graph.predict(self.objects[2].name,x)==target_teacher(x) for x in DOMAIN))

    def test_source_poison_refuses_repair(self):
        rev,graph=self.new()
        anchors=anchor_cases()
        bad=tuple((bool(source_teacher(x) or x[0] or x[1]),sibling_teacher(x)) for x in anchors)
        self.assertFalse(rev.verify_anchors(bad,anchors))
        self.assertIsNone(rev.question())
        self.assertIsNone(graph.predict(self.objects[0].name,DOMAIN[67]))

    def test_independent_audit_can_revoke(self):
        rev,graph=self.verified()
        while rev.question() is not None:
            q=rev.question();rev.observe(q,new_teacher(q.state))
        x=self.partition[4][0]
        rev.audit(x,not new_teacher(x))
        self.assertFalse(rev.accepted)
        self.assertIsNone(graph.predict(self.objects[2].name,x))

    def test_unscheduled_query_rejected(self):
        rev,_=self.verified()
        q=rev.question()
        with self.assertRaises(ValueError):rev.observe(q,1)
        with self.assertRaises(ValueError):rev.observe(None,False)
        self.assertEqual(rev.report()['new_target_query_labels'],0)

    def test_duplicate_observation_and_audit_rejected(self):
        rev,_=self.verified()
        q=rev.question();rev.observe(q,new_teacher(q.state))
        with self.assertRaises(ValueError):rev.observe(q,new_teacher(q.state))
        while rev.question() is not None:
            q=rev.question();rev.observe(q,new_teacher(q.state))
        audit=self.partition[4][0]
        rev.audit(audit,new_teacher(audit))
        with self.assertRaises(ValueError):rev.audit(audit,new_teacher(audit))

    def test_probes_audits_training_and_test_disjoint(self):
        a,b,c,d,e,f=split(12601)
        self.assertEqual(len(set(a+b+c+d+e+f)),256)
        self.assertEqual((len(a),len(b),len(c),len(d),len(e),len(f)),(8,80,64,48,2,54))

    def test_no_previous_example_rows_or_target_labels_in_state(self):
        rev,_=self.complete()
        rep=rev.report()
        self.assertEqual(rep['saved_training_examples'],0)
        self.assertEqual(rep['stored_query_labels'],0)
        self.assertEqual(rep['anchor_supervised_labels'],16)
        self.assertEqual(rep['audit_supervised_labels'],2)
        self.assertGreaterEqual(rep['new_target_probe_action_activations'],rep['new_target_query_labels'])

    def test_cycle_in_registry_rejected(self):
        rev,_=self.new()
        p,s,t,d=self.objects
        with self.assertRaises(ValueError):
            SafeConceptRegistry(rev,(d,),{p.name:(s.name,),s.name:(p.name,),t.name:(p.name,),d.name:(t.name,)})

    def test_altered_knowledge_version_fails_closed(self):
        rev,graph=self.verified()
        original=self.objects[0].fingerprint
        try:
            self.objects[0].fingerprint='0'*64
            with self.assertRaises(RuntimeError):graph.predict(self.objects[0].name,DOMAIN[1])
        finally:
            self.objects[0].fingerprint=original

    def test_wider_than_supported_relation_abstains(self):
        rev,graph=self.verified()
        # Four-way parity is not a composition of a parity-3 source with one
        # raw feature? The XOR of all eight features is definitely out of class.
        for _ in range(24):
            q=rev.question()
            if q is None:break
            rev.observe(q,bool(sum(q.state)%2))
        self.assertFalse(rev.accepted)
        self.assertIsNone(graph.predict(self.objects[2].name,DOMAIN[81]))

if __name__=='__main__':unittest.main()
