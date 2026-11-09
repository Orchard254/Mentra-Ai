"""Synthetic compositional concept-learning tests; no neural optimizer or replay."""
import copy
import unittest
from itertools import product

from mentra.concept_beliefs import ConceptBelief
from mentra.concept_composition import EvolvingConcept, StreamingConceptComposer
from mentra.concept_guard_study import outclass_split
from mentra.concept_world import FEATURES, WORLDS, split_world


PUBLIC_FUNCTIONS = (
    ('xor_01', lambda x: x[0] != x[1]),
    ('or_01', lambda x: x[0] or x[1]),
    ('and_or_01_2', lambda x: (x[0] and x[1]) or x[2]),
)


def learn(name, train, outcome):
    model = EvolvingConcept(name, FEATURES)
    for x in train:
        model.observe(x, bool(outcome(x)))
    return model


class CompositionalLearningTests(unittest.TestCase):
    def test_invents_new_or_xor_and_composed_or_rules(self):
        ordered = outclass_split()
        for name, fn in PUBLIC_FUNCTIONS:
            with self.subTest(name=name):
                model = learn(name, ordered[:40], fn)
                self.assertEqual(model.define()['status'], 'PROVISIONAL_COMPOSED_DEFINITION')
                self.assertEqual(sum(model.predict(x) == fn(x) for x in ordered[40:]), 24)
                expression = model.define()['expression']
                self.assertEqual(expression['type'], 'COMPOSED_DNF_HYPOTHESIS')
                self.assertGreaterEqual(len(expression['terms']), 2)
                self.assertEqual(model.state_summary()['stored_raw_examples'], 0)

    def test_preserves_four_in_class_concepts_without_needless_expansion(self):
        for world in WORLDS:
            with self.subTest(concept=world.name):
                train, heldout = split_world(world)
                model = learn(world.name, train, world.outcome)
                self.assertEqual(model.define()['status'], 'PROVISIONAL_DEFINITION')
                self.assertFalse(model.state_summary()['composed_rule_active'])
                self.assertEqual(sum(model.predict(x) == world.outcome(x) for x in heldout), 24)

    def test_abstains_when_four_way_parity_exceeds_three_way_capacity(self):
        sequence = outclass_split()
        fn = lambda x: sum(x[:4]) % 2 == 1
        model = learn('unrepresentable_parity_4', sequence[:40], fn)
        self.assertEqual(model.define()['status'], 'NO_SUPPORTED_COMPOSITION')
        self.assertTrue(all(model.predict(x) is None for x in sequence[40:]))
        self.assertIsNone(model.minimum_counterfactual(sequence[40]))

    def test_known_false_positive_is_not_concealed(self):
        # Beyond the three-way interaction budget: the small public split can
        # admit a spurious lower-arity concept with poor heldout behavior.
        sequence = outclass_split()
        fn = lambda x: ((x[0] and x[1]) or x[2]) and x[3]
        model = learn('unrepresented_four_way_gate', sequence[:40], fn)
        actual = sum(model.predict(x) == fn(x) for x in sequence[40:])
        self.assertLess(actual, 24)
        self.assertEqual(model.state_summary()['observations'], 40)

    def test_composed_counterfactual_is_rule_prediction_not_causality(self):
        seq = outclass_split()
        model = learn('xor', seq[:40], lambda x: x[0] != x[1])
        x = (False, False, False, False, False, False)
        change = model.minimum_counterfactual(x)
        self.assertEqual(len(change), 1)
        y = list(x)
        for name, value in change:
            y[FEATURES.index(name)] = value
        self.assertNotEqual(model.predict(x), model.predict(tuple(y)))

    def test_question_request_targets_under_observed_interaction(self):
        c = StreamingConceptComposer('test', FEATURES)
        all_inputs = tuple(product((False, True), repeat=6))
        for x in all_inputs[:20]:
            c.observe(x, x[0] != x[1])
        asked = c.ask_next(all_inputs[20:])
        self.assertIn(asked, all_inputs[20:])
        self.assertEqual(asked, c.ask_next(all_inputs[20:]))
        with self.assertRaises(ValueError):
            c.ask_next(())
        with self.assertRaises(ValueError):
            c.ask_next((asked, asked))
        with self.assertRaises(TypeError):
            c.ask_next(((1, False, False, False, False, False),))

    def test_correction_requires_revalidation_and_does_not_change_count(self):
        ordered = outclass_split()
        m = learn('xor', ordered[:40], lambda x: x[0] != x[1])
        point = ordered[0]
        n = m.state_summary()['observations']
        original = point[0] != point[1]
        m.correct(point, old_outcome=original, new_outcome=not original)
        self.assertEqual(m.state_summary()['observations'], n)
        self.assertEqual(m.define()['status'], 'EVIDENCE_REAUDIT_REQUIRED')
        self.assertIsNone(m.predict(ordered[-1]))
        stored = m.export_belief()
        self.assertEqual(EvolvingConcept.from_belief(stored).define()['status'],
                         'EVIDENCE_REAUDIT_REQUIRED')

    def test_correction_bad_input_is_atomic(self):
        m = StreamingConceptComposer('xor', FEATURES)
        sample = (False, False, False, False, False, False)
        m.observe(sample, False)
        before = m.export_belief()
        with self.assertRaises(ValueError):
            m.correct(sample, old_outcome=True, new_outcome=False)
        self.assertEqual(m.export_belief(), before)
        with self.assertRaises(TypeError):
            m.observe(sample, 0)
        self.assertEqual(m.export_belief(), before)

    def test_fixed_size_aggregate_state_no_examples_saved(self):
        m = StreamingConceptComposer('xor', FEATURES)
        self.assertEqual(m.scalar_count_slots, 466)
        all_inputs = tuple(product((False, True), repeat=6))
        for i in range(500):
            x = all_inputs[i % len(all_inputs)]
            m.observe(x, x[0] != x[1])
        self.assertEqual(m.state_summary()['marginal_scalar_count_slots'], 466)
        state = m.export_belief()
        self.assertEqual(state['observations'], 500)
        self.assertFalse(any(k in state for k in ('examples', 'history', 'raw_features')))
        self.assertEqual(m.state_summary()['stored_raw_examples'], 0)
        # An exported snapshot is a defensive copy, not live mutable counters.
        original = m.export_belief()['marginals'][0][0][0]
        state['marginals'][0][0][0] = 999999
        self.assertEqual(m.export_belief()['marginals'][0][0][0], original)

    def test_serialization_preserves_new_rule_without_example_replay(self):
        seq = outclass_split()
        m = learn('or', seq[:40], lambda x: x[0] or x[1])
        saved = m.export_belief()
        replayed = EvolvingConcept.from_belief(saved)
        self.assertEqual(replayed.define(), m.define())
        self.assertEqual([replayed.predict(x) for x in seq[40:]],
                         [m.predict(x) for x in seq[40:]])
        self.assertEqual(saved['composition']['observations'], 40)
        self.assertEqual(replayed.state_summary()['stored_raw_examples'], 0)

    def test_rejects_corrupted_or_forged_snapshots(self):
        seq = outclass_split()
        m = learn('or', seq[:40], lambda x: x[0] or x[1])
        state = m.export_belief()
        for kind in ('wrong_total', 'negative_count', 'wrong_concept', 'wrong_correction'):
            bad = copy.deepcopy(state)
            if kind == 'wrong_total':
                bad['composition']['marginals'][0][0][0] += 1
            elif kind == 'negative_count':
                bad['composition']['marginals'][1][0][0] = -1
            elif kind == 'wrong_concept':
                bad['composition']['name'] = 'different_name'
            else:
                bad['composition']['corrections'] = 1
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    EvolvingConcept.from_belief(bad)

    def test_update_order_does_not_change_composition_aggregate(self):
        sample = outclass_split()[:40]
        a = StreamingConceptComposer('a', FEATURES)
        b = StreamingConceptComposer('a', FEATURES)
        for x in sample:
            a.observe(x, x[0] != x[1])
        for x in reversed(sample):
            b.observe(x, x[0] != x[1])
        self.assertEqual(a.export_belief(), b.export_belief())
        self.assertEqual(a.candidate(), b.candidate())

    def test_compound_rule_not_preloaded_before_feedback(self):
        m = StreamingConceptComposer('xor', FEATURES)
        self.assertIsNone(m.candidate())
        self.assertEqual(m.state_summary()['learned_rule_terms'], 0)
        self.assertEqual(m.observations, 0)
        self.assertIn('need new evidence', m.explain())


class InteractionGrowthTests(unittest.TestCase):
    FEATURES8 = tuple('abcdefgh')

    @staticmethod
    def _segments(seed):
        from hashlib import sha256
        samples = tuple(product((False, True), repeat=8))
        order = sorted(samples, key=lambda x: sha256(
            (f"MENTRA_CONCEPT_GROWTH_V1|{seed}|" +
             ''.join('1' if v else '0' for v in x)).encode()).hexdigest())
        return tuple(order[:40]), tuple(order[40:170]), tuple(order[170:])

    @staticmethod
    def _parity(x):
        return sum(x[:4]) % 2 == 1

    def test_learning_new_four_feature_relationship_needs_fresh_evidence(self):
        for seed in (6101, 6102, 6103):
            first, additional, heldout = self._segments(seed)
            self.assertFalse(set(first) & set(additional))
            self.assertFalse(set(first) & set(heldout))
            self.assertFalse(set(additional) & set(heldout))
            learner = EvolvingConcept('four_way_parity', self.FEATURES8)
            for x in first:
                learner.observe(x, self._parity(x))
            self.assertEqual(learner.define()['status'], 'NO_SUPPORTED_COMPOSITION')
            self.assertIsNone(learner.predict(heldout[0]))
            learner.expand_capacity(4)
            self.assertEqual(learner._composer.scalar_count_slots, 3394)
            self.assertEqual(learner._composer._start_by_arity, [0,0,0,0,40])
            self.assertIsNone(learner.predict(heldout[0]))
            # Never replay first-stage examples into the new fourth-order bank.
            for x in additional:
                learner.observe(x, self._parity(x))
            self.assertEqual(learner.define()['status'], 'PROVISIONAL_COMPOSED_DEFINITION')
            self.assertEqual(sum(learner.predict(x) == self._parity(x) for x in heldout), 86)
            self.assertEqual(learner.state_summary()['stored_raw_examples'], 0)
            self.assertEqual(learner._composer.candidate().subset, (0,1,2,3))
            persisted = EvolvingConcept.from_belief(learner.export_belief())
            self.assertEqual(persisted.define(), learner.define())
            self.assertEqual([persisted.predict(x) for x in heldout],
                             [learner.predict(x) for x in heldout])

    def test_extra_capacity_is_requested_only_on_misfit(self):
        features = self.FEATURES8
        learner = EvolvingConcept('xor', features)
        with self.assertRaises(ValueError):
            learner.expand_capacity(4)
        stage, rest, heldout = self._segments(6101)
        for x in stage:
            learner.observe(x, x[0]!=x[1])
        with self.assertRaises(ValueError):
            learner.expand_capacity(4)  # In-class XOR already explained.
        for x in rest:
            learner.observe(x, x[0]!=x[1])
        self.assertEqual(sum(learner.predict(x) == (x[0]!=x[1]) for x in heldout), 86)

    def test_expansion_does_not_invent_prior_high_order_observations(self):
        a,b,c = self._segments(6102)
        learner = EvolvingConcept('p4', self.FEATURES8)
        for x in a:
            learner.observe(x, self._parity(x))
        learner.expand_capacity(4)
        # Newly introduced 4-way counts are zero: this is NOT replay.
        state = learner.export_belief()['composition']
        self.assertEqual(state['first_observation_by_arity'], [0,0,0,0,40])
        fourth = [arr for subset,arr in zip(learner._composer._subsets, state['marginals'])
                  if len(subset)==4]
        self.assertTrue(all(sum(sum(row) for row in arr)==0 for arr in fourth))
        for x in b:
            learner.observe(x,self._parity(x))
        after = learner.export_belief()['composition']
        fourth = [arr for subset,arr in zip(learner._composer._subsets,after['marginals'])
                  if len(subset)==4]
        self.assertTrue(all(sum(sum(row) for row in arr)==130 for arr in fourth))
        self.assertTrue(all(sum(sum(row) for row in arr)==170
                            for subset,arr in zip(learner._composer._subsets,after['marginals'])
                            if len(subset)<=3))

    def test_after_growth_correction_without_event_provenance_fails_closed(self):
        a,b,c=self._segments(6101)
        learner=EvolvingConcept('p4',self.FEATURES8)
        for x in a:learner.observe(x,self._parity(x))
        learner.expand_capacity(4)
        before=learner.export_belief()
        with self.assertRaisesRegex(RuntimeError,'PROVENANCE'):
            learner.correct(a[0],old_outcome=self._parity(a[0]),
                            new_outcome=not self._parity(a[0]))
        self.assertEqual(before,learner.export_belief())

    def test_expanded_snapshot_rejects_impossible_evidence_windows(self):
        a,b,c=self._segments(6101)
        learner=EvolvingConcept('p4',self.FEATURES8)
        for x in a:learner.observe(x,self._parity(x))
        learner.expand_capacity(4)
        for x in b:learner.observe(x,self._parity(x))
        original=learner.export_belief()
        for tamper in ('before_start','future_start','inconsistent_counts','negative_count'):
            corrupted=copy.deepcopy(original)
            s=corrupted['composition']
            if tamper=='before_start':s['first_observation_by_arity'][4]=-1
            elif tamper=='future_start':s['first_observation_by_arity'][4]=200
            elif tamper=='inconsistent_counts':s['marginals'][-1][0][0]+=1
            else:s['marginals'][-1][0][1]=-1
            with self.subTest(tamper=tamper):
                with self.assertRaises(ValueError):
                    EvolvingConcept.from_belief(corrupted)

    def test_can_still_abstain_at_maximum_supported_capacity(self):
        a,b,c=self._segments(6103)
        # 5-way parity is beyond this prototype's 4-way maximum.
        f=lambda x:sum(x[:5])%2==1
        learner=EvolvingConcept('p5',self.FEATURES8)
        for x in a:learner.observe(x,f(x))
        self.assertEqual(learner.define()['status'],'NO_SUPPORTED_COMPOSITION')
        learner.expand_capacity(4)
        for x in b:learner.observe(x,f(x))
        self.assertEqual(learner.define()['status'],'NO_SUPPORTED_COMPOSITION')
        self.assertTrue(all(learner.predict(x) is None for x in c))
        with self.assertRaises(ValueError):learner.expand_capacity(5)


if __name__ == '__main__':
    unittest.main()
