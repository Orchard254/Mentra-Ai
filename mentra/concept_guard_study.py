"""Public diagnostic follow-on: evidence-fit guard versus in-class and XOR/OR.

These cases were already inspected during heuristic design. The resulting
numbers are *developmental* and must not be treated as held-out confirmation.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import product
import json

from mentra.concept_beliefs import ConceptBelief
from mentra.concept_guardrails import GuardedConceptBelief
from mentra.concept_world import FEATURES, WORLDS, split_world


def outclass_split():
    points = tuple(product((False, True), repeat=len(FEATURES)))
    return tuple(sorted(points, key=lambda x: sha256(
        ("MENTRA_CONCEPT_V1|xor|" + "".join("1" if b else "0" for b in x))
        .encode()).hexdigest()))


def study() -> dict:
    conditions = [(w.name, *split_world(w), w.outcome, True) for w in WORLDS]
    ordered = outclass_split()
    conditions.extend((name, ordered[:40], ordered[40:], func, False)
                      for name, func in (
                          ("xor_01", lambda x: x[0] != x[1]),
                          ("or_01", lambda x: x[0] or x[1]),
                          ("and_or_01_2", lambda x: (x[0] and x[1]) or x[2]),
                      ))
    records = []
    for name, train, test, target, in_class in conditions:
        raw = ConceptBelief(name, FEATURES)
        guarded = GuardedConceptBelief(name, FEATURES)
        for item in train:
            y = target(item)
            raw.observe(item, y)
            guarded.observe(item, y)
        if len(train) != 40 or len(test) != 24 or set(train)&set(test):
            raise AssertionError("INVALID_DEVELOPMENT_SPLIT")
        guarded_preds = [guarded.predict(item) for item in test]
        raw_preds = [raw.predict(item) for item in test]
        covered = sum(p is not None for p in guarded_preds)
        accepted_correct = sum(p is not None and p == target(item)
                               for p,item in zip(guarded_preds, test))
        records.append({
            "concept": name,
            "inside_predefined_hypothesis_class": in_class,
            "train_count": len(train),
            "development_count": len(test),
            "original_unguarded_accuracy": sum(p == target(x) for p,x in zip(raw_preds,test))/len(test),
            "original_posterior_mode_mass": raw.define().hypothesis_mass,
            "guard_status": guarded.fit_status(),
            "guard_defines": guarded.define().status == "PROVISIONAL_DEFINITION",
            "guard_covered": covered,
            "guard_coverage": covered/len(test),
            "guard_selective_correct": accepted_correct,
            "guard_selective_accuracy": accepted_correct/covered if covered else None,
            "guard_summary": guarded.state_summary(),
            "next_action": guarded.next_action(),
        })
    return {
        "study": "MENTRA_CONCEPT_FORMATION_V1_FIT_GUARD_DEVELOPMENT",
        "status": "PUBLIC_CASE_HEURISTIC_DEVELOPMENT_NOT_CONFIRMATORY",
        "teacher_supplies_feature_schema_and_binary_answers": True,
        "heuristic_thresholds_inspected_against_these_same_cases": True,
        "no_raw_example_storage": True,
        "neural_optimizer_steps": 0,
        "general_semantic_understanding_demonstrated": False,
        "public_test_conditions": records,
    }


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, sort_keys=True))
