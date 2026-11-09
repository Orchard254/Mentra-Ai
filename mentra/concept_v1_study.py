"""Read-only CPU symbolic concept-formation feasibility, not neural training.

Teacher supplies grounded binary feedback. Learner has no stored examples or
oracle access; it outputs compact, revisable property predicates. Reports
held-out positive recall and negative specificity, not accuracy alone.
"""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json

from mentra.concept_beliefs import ConceptBelief
from mentra.concept_world import FEATURES, WORLDS, split_world


def study() -> dict:
    rows = []
    for world in WORLDS:
        train, test = split_world(world)
        learner = ConceptBelief(world.name, FEATURES)
        before = learner.define()
        if before.status != "INSUFFICIENT_EVIDENCE":
            raise AssertionError("CONCEPT_PREJUDGED_BEFORE_EXPERIENCE")
        for features in train:
            learner.observe(features, world.outcome(features))
        predictions = [(features,world.outcome(features),learner.predict(features))
                       for features in test]
        tp = sum(label and prediction is True for _,label,prediction in predictions)
        tn = sum(not label and prediction is False for _,label,prediction in predictions)
        abstain = sum(prediction is None for _,_,prediction in predictions)
        positive = sum(label for _,label,_ in predictions)
        negative = len(test)-positive
        definition = learner.define()
        # Null model predicts most common training label; still count the
        # correct class-conditional values, not just overall accuracy.
        train_pos = sum(world.outcome(features) for features in train)
        prior = train_pos > len(train)//2
        majority_correct = sum(label == prior for _,label,_ in predictions)
        # Explicit retrieval comparator; unlike the learner, this stores every
        # training example. Choose closest Hamming-distance record (fixed ties).
        nearest_correct = 0
        for x, label, _ in predictions:
            nearest = min(train, key=lambda t: sum(a != b for a, b in zip(t, x)))
            nearest_correct += int(world.outcome(nearest) == label)
        test_signatures = set(test)
        if test_signatures.intersection(train):
            raise AssertionError("EVALUATION_INPUT_REPEATED_IN_TRAINING")
        rows.append({
            "concept": world.name,
            "train_examples_seen": len(train),
            "heldout_unique_inputs": len(test),
            "heldout_positives": positive,
            "heldout_negatives": negative,
            "true_positives": tp,
            "true_negatives": tn,
            "abstentions": abstain,
            "heldout_accuracy": (tp+tn)/len(test),
            "positive_recall": tp/positive,
            "negative_specificity": tn/negative,
            "majority_baseline_accuracy": majority_correct/len(test),
            "one_nearest_exemplar_accuracy": nearest_correct/len(test),
            "derived_definition": asdict(definition),
            "own_words": definition.in_words(),
            "belief_state": learner.state_summary(),
        })
    # Deliberate out-of-class challenge. XOR cannot be expressed as a single
    # conjunction of <=3 signed predicates, but the model may still become
    # overconfident. Report this rather than suppressing the failure case.
    xor_world = list(product((False, True), repeat=len(FEATURES)))
    xor_world.sort(key=lambda x: sha256(("MENTRA_CONCEPT_V1|xor|" +
                      "".join("1" if b else "0" for b in x)).encode()).hexdigest())
    x_train, x_test = tuple(xor_world[:40]), tuple(xor_world[40:])
    xor_learner = ConceptBelief("xor_affordance", FEATURES)
    for x in x_train:
        xor_learner.observe(x, x[0] != x[1])
    xor_correct = sum(xor_learner.predict(x) == (x[0] != x[1]) for x in x_test)
    xor_diag = {
        "out_of_hypothesis_class": True,
        "description": "XOR of two observed features cannot be a single conjunction",
        "seen": len(x_train), "heldout": len(x_test),
        "correct": xor_correct,
        "heldout_accuracy": xor_correct / len(x_test),
        "potentially_misleading_definition_confidence": xor_learner.define().hypothesis_mass,
        "confidence_is_not_proof_of_correct_meaning": True,
    }
    return {
        "out_of_class_diagnostic": xor_diag,
        "study": "MENTRA_CONCEPT_FORMATION_V1_SYMBOLIC_PREFLIGHT",
        "status": "BOUNDED_SYNTHETIC_CONCEPT_INDUCTION_ONLY",
        "model_type": "finite_hypothesis_bayesian_updater_not_neural",
        "teacher_provides_meaningful_binary_feedback": True,
        "free_form_language_generation": False,
        "unsupervised_concept_discovery": False,
        "causal_understanding_proven": False,
        "neural_optimizer_steps": 0,
        "foundation_v1_changed": False,
        "results": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, sort_keys=True))
