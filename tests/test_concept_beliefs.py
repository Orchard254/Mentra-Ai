"""Tests that distinguish compressed concepts from copied examples (CPU only)."""
import unittest
from dataclasses import asdict
from itertools import product

from mentra.concept_beliefs import ConceptBelief
from mentra.concept_world import FEATURES, WORLDS, split_world
from mentra.concept_v1_study import study


class ConceptFormationTests(unittest.TestCase):
    def test_explanations_are_inferred_not_given_as_rules(self):
        for world in WORLDS:
            with self.subTest(world=world.name):
                model = ConceptBelief(world.name, FEATURES)
                self.assertEqual(model.define().status, "INSUFFICIENT_EVIDENCE")
                train, test = split_world(world)
                for features in train:
                    model.observe(features, world.outcome(features))
                definition = model.define()
                self.assertEqual(definition.status, "PROVISIONAL_DEFINITION")
                self.assertGreater(definition.hypothesis_mass, 0.6)
                conditions = set(definition.conditions)
                expected = {(name, True) for name in world.positive_features} | {
                    (name, False) for name in world.negative_features}
                self.assertEqual(conditions, expected)
                self.assertIn(world.name, definition.in_words())
                self.assertNotIn("cannot yet", definition.in_words())
                self.assertTrue(all(model.predict(x) == world.outcome(x) for x in test))

    def test_heldout_inputs_are_never_an_observation(self):
        for world in WORLDS:
            train, test = split_world(world)
            self.assertEqual((len(train), len(test)), (40, 24))
            self.assertFalse(set(train).intersection(test))
            self.assertEqual(len(set(train) | set(test)), 64)
            self.assertGreater(sum(world.outcome(x) for x in test), 0)
            self.assertGreater(sum(not world.outcome(x) for x in test), 0)

    def test_compressed_belief_state_is_not_examples(self):
        model = ConceptBelief("unspecified_affordance", FEATURES)
        initial_slots = model.state_summary()["scalar_belief_slots"]
        self.assertEqual(initial_slots, 233)
        samples = tuple(product((False, True), repeat=6))
        for i in range(2000):
            model.observe(samples[i%len(samples)], bool(i%2))
        summary = model.state_summary()
        self.assertEqual(summary["observations"], 2000)
        self.assertEqual(summary["stored_raw_examples"], 0)
        self.assertEqual(summary["scalar_belief_slots"], initial_slots)
        self.assertFalse(any(hasattr(model, name) for name in ("examples", "history", "memory", "objects")))

    def test_revise_teacher_label_matches_clean_posterior_without_example_history(self):
        world = WORLDS[0]
        train, _ = split_world(world)
        correct = ConceptBelief(world.name, FEATURES)
        mistaken = ConceptBelief(world.name, FEATURES)
        corrupted_index = 5
        for i, features in enumerate(train):
            outcome = world.outcome(features)
            correct.observe(features, outcome)
            mistaken.observe(features, not outcome if i == corrupted_index else outcome)
        old = not world.outcome(train[corrupted_index])
        mistaken.correct(train[corrupted_index], old_outcome=old, new_outcome=not old)
        for features in train:
            self.assertAlmostEqual(correct.predict_probability(features),
                                   mistaken.predict_probability(features), places=11)
        self.assertEqual(mistaken.observations, len(train))
        self.assertEqual(correct.define().conditions, mistaken.define().conditions)

    def test_counterfactual_changes_the_inferred_rule(self):
        world = WORLDS[0]
        learner = ConceptBelief(world.name, FEATURES)
        train, _ = split_world(world)
        for x in train:
            learner.observe(x, world.outcome(x))
        present = (True, True, False, False, False, False)
        self.assertTrue(learner.predict(present))
        edits = learner.minimum_counterfactual(present)
        self.assertIsNotNone(edits)
        changed = list(present)
        for name, value in edits:
            changed[FEATURES.index(name)] = value
        self.assertFalse(learner.predict(tuple(changed)))

    def test_invalid_or_untrusted_observations_fail_closed(self):
        m = ConceptBelief("can_hold_liquid", FEATURES)
        with self.assertRaises(TypeError): m.observe((False,)*5 + (1,), False)
        with self.assertRaises(ValueError): m.observe((False,)*5, True)
        with self.assertRaises(TypeError): m.observe((False,)*6, 1)
        with self.assertRaises(ValueError): m.correct((False,)*6, old_outcome=True, new_outcome=False)
        with self.assertRaises(ValueError): ConceptBelief("", FEATURES)
        with self.assertRaises(ValueError): ConceptBelief("valid", ("duplicate", "duplicate"))
        with self.assertRaises(ValueError): m.define(min_mass=0)

    def test_every_result_has_positive_recall_and_majority_baseline(self):
        summary = study()
        self.assertFalse(summary["unsupervised_concept_discovery"])
        self.assertEqual(summary["neural_optimizer_steps"], 0)
        self.assertEqual(len(summary["results"]), 4)
        for result in summary["results"]:
            self.assertEqual(result["heldout_unique_inputs"], 24)
            self.assertEqual(result["true_positives"], result["heldout_positives"])
            self.assertEqual(result["true_negatives"], result["heldout_negatives"])
            self.assertEqual(result["abstentions"], 0)
            self.assertGreater(result["heldout_accuracy"], result["majority_baseline_accuracy"])
            self.assertEqual(result["belief_state"]["stored_raw_examples"], 0)


if __name__ == "__main__":
    unittest.main()

class ConceptQuestionsAndPersistence(unittest.TestCase):
    def test_active_question_selects_uncertain_unseen_candidate(self):
        world = WORLDS[0]
        train, test = split_world(world)
        belief = ConceptBelief(world.name, FEATURES)
        for features in train[:8]:
            belief.observe(features, world.outcome(features))
        query = belief.ask_next(test)
        self.assertIn(query, test)
        scores = [belief.predict_probability(x) * (1-belief.predict_probability(x))
                  for x in test]
        self.assertAlmostEqual(belief.predict_probability(query) *
                               (1-belief.predict_probability(query)), max(scores))
        with self.assertRaises(ValueError): belief.ask_next(())
        with self.assertRaises(ValueError): belief.ask_next((query, query))

    def test_learned_compressed_beliefs_survive_json_round_trip(self):
        import json
        world = WORLDS[2]
        train, test = split_world(world)
        belief = ConceptBelief(world.name, FEATURES)
        for features in train:
            belief.observe(features, world.outcome(features))
        payload = json.loads(json.dumps(belief.export_belief()))
        self.assertEqual(set(payload), {"format", "concept", "features",
                                        "max_conditions", "noise", "complexity_penalty",
                                        "observations", "log_scores"})
        self.assertNotIn("examples", payload)
        restored = ConceptBelief.from_belief(payload)
        self.assertEqual(restored.state_summary(), belief.state_summary())
        self.assertEqual(restored.define(), belief.define())
        for features in test:
            self.assertAlmostEqual(restored.predict_probability(features),
                                   belief.predict_probability(features))
        bad = dict(payload)
        bad["log_scores"] = payload["log_scores"][:-1]
        with self.assertRaises(ValueError): ConceptBelief.from_belief(bad)
        bad = dict(payload)
        bad["log_scores"] = [float("nan")] * len(payload["log_scores"])
        with self.assertRaises(ValueError): ConceptBelief.from_belief(bad)
        bad = dict(payload)
        bad["examples"] = [[True, False]]
        with self.assertRaises(ValueError): ConceptBelief.from_belief(bad)

class ScientificBoundaryTests(unittest.TestCase):
    def test_out_of_hypothesis_class_study_reports_overconfidence(self):
        diagnostic = study()["out_of_class_diagnostic"]
        self.assertTrue(diagnostic["out_of_hypothesis_class"])
        self.assertEqual(diagnostic["correct"], 17)
        self.assertEqual(diagnostic["heldout"], 24)
        self.assertGreater(diagnostic["potentially_misleading_definition_confidence"], .9)
        self.assertTrue(diagnostic["confidence_is_not_proof_of_correct_meaning"])

    def test_one_nearest_example_is_measured_but_not_part_of_learner(self):
        results = study()["results"]
        self.assertEqual([round(x["one_nearest_exemplar_accuracy"] * 24)
                          for x in results], [23, 20, 22, 21])
        for x in results:
            self.assertEqual(x["belief_state"]["stored_raw_examples"], 0)

    def test_permanent_belief_is_one_constant_sized_state_per_concept(self):
        model = ConceptBelief("generic", FEATURES)
        initial = model.export_belief()
        for _ in range(3):
            for vector in product((False, True), repeat=6):
                model.observe(vector, vector[0])
        final = model.export_belief()
        self.assertEqual(len(initial["log_scores"]), len(final["log_scores"]))
        self.assertEqual(set(initial), set(final))
        self.assertEqual(final["observations"], 192)
