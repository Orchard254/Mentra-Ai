"""Developmental audit of invented Boolean relations and capacity growth.

Public synthetic label functions belong ONLY in this experiment/evaluator.
No gradient, raw-example library, LLM calls, private test or Foundation runs.
All observations and splits have been visible during design: not confirmatory.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import product
import json

from mentra.concept_composition import EvolvingConcept
from mentra.concept_guardrails import GuardedConceptBelief
from mentra.concept_guard_study import outclass_split
from mentra.concept_world import FEATURES, WORLDS, split_world


def _evaluate(model, examples, f):
    outcomes = [(model.predict(x), bool(f(x))) for x in examples]
    covered = sum(p is not None for p, _ in outcomes)
    correct = sum(p is not None and p == truth for p, truth in outcomes)
    return {"covered": covered, "correct": correct, "n": len(examples),
            "coverage": covered / len(examples),
            "selective_accuracy": correct / covered if covered else None,
            "full_grid_correct_fraction": correct / len(examples)}


def _eight_split(seed):
    features = tuple("abcdefgh")
    universe = tuple(product((False, True), repeat=len(features)))
    ranked = tuple(sorted(universe, key=lambda x: sha256(
        (f"MENTRA_CONCEPT_GROWTH_V1|{seed}|" +
         "".join("1" if v else "0" for v in x)).encode()).hexdigest()))
    first, second, development = ranked[:40], ranked[40:170], ranked[170:]
    if len(set(first + second + development)) != 256:
        raise AssertionError("NONDISJOINT_GROWTH_SPLIT")
    return features, first, second, development


def audit():
    old_cases = []
    for world in WORLDS:
        a,b=split_world(world)
        m=EvolvingConcept(world.name,FEATURES)
        for x in a:
            m.observe(x,world.outcome(x))
        old_cases.append({"name":world.name,"expansion_used":False,
                          "source_observations":len(a),
                          "development":_evaluate(m,b,world.outcome),
                          "definition_status":m.define()["status"]})
    expressions=[]
    seq=outclass_split()
    for name,f in (("xor_01",lambda x:x[0]!=x[1]),
                   ("or_01",lambda x:x[0] or x[1]),
                   ("and_or_01_2",lambda x:(x[0] and x[1]) or x[2])):
        m=EvolvingConcept(name,FEATURES)
        for x in seq[:40]:
            m.observe(x,f(x))
        expressions.append({"name":name,"observations":40,
                            "definition":m.define(),
                            "development":_evaluate(m,seq[40:],f),
                            "retained_examples":m.state_summary()["stored_raw_examples"]})
    growth=[]
    for seed in (6101,6102,6103):
        feature_names, first, additional, heldout = _eight_split(seed)
        fn=lambda x:sum(x[:4])%2==1
        grown=EvolvingConcept("parity4",feature_names)
        fixed=EvolvingConcept("parity4_fixed3",feature_names)
        for x in first:
            grown.observe(x,fn(x))
            fixed.observe(x,fn(x))
        before_status=grown.define()["status"]
        grown.expand_capacity(4)
        no_backfill = all(sum(sum(row) for row in cells)==0
                          for k,cells in grown._composer._counts.items() if len(k)==4)
        for x in additional:
            grown.observe(x,fn(x))
            fixed.observe(x,fn(x))
        growth.append({"seed":seed,"initial_observations":40,
                       "fresh_additional_observations":130,
                       "development_count":86,"state_after_initial":before_status,
                       "new_fourway_stats_started_empty":no_backfill,
                       "growth_status":grown.define()["status"],
                       "grown":_evaluate(grown,heldout,fn),
                       "fixed3":_evaluate(fixed,heldout,fn),
                       "grown_counts":grown.state_summary(),
                       "formula":grown.define().get("expression")})
    # A compact grammar can still select a spurious rule from limited data.
    counterexample=lambda x:((x[0] and x[1]) or x[2]) and x[3]
    falsepos=EvolvingConcept("unrepresented_four_way_gate",FEATURES)
    for x in seq[:40]:falsepos.observe(x,counterexample(x))
    harder=lambda x:sum(x[:5])%2==1
    f8,a,b,c=_eight_split(6103)
    unresolved=EvolvingConcept("parity5",f8)
    for x in a:unresolved.observe(x,harder(x))
    unresolved.expand_capacity(4)
    for x in b:unresolved.observe(x,harder(x))
    return {
        "study":"MENTRA_CONCEPT_COMPOSITION_AND_INCREMENTAL_CAPACITY_DEVELOPMENT_V1",
        "status":"PUBLIC_SYNTHETIC_RESEARCH_NOT_CONFIRMATORY",
        "teacher_provides_features_and_binary_outcomes":True,
        "raw_examples_in_learner":0,
        "learned_natural_language_or_causality":False,
        "neural_training_or_optimizer_steps":0,
        "frozen_foundation_modified":False,
        "reported_trials_not_model_selection":True,
        "preexisting_four_concepts":old_cases,
        "new_threeway_or_less_expressions":expressions,
        "incremental_fourway_parity":growth,
        "known_misspecification_failure":{
            "concept":"four_way_and_or",
            "status":falsepos.define()["status"],
            "development":_evaluate(falsepos,seq[40:],counterexample),
            "meaning":"A too-simple expression can fit observed data yet fail on unfamiliar combinations."},
        "five_feature_parity_unrepresented":{
            "status":unresolved.define()["status"],
            "development":_evaluate(unresolved,c,harder)},
        "interpretation": (
            "Demonstrates bounded rule synthesis from aggregate evidence, "
            "not open-ended feature/meaning discovery. Expansion to order 4 "
            "requires 130 fresh observations after 40 initial examples; "
            "older examples are not replayed into new interaction counters. "
            "Definitions remain provisional and a four-way lookalike false "
            "positive survives the guard."
        ),
    }


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,sort_keys=True))
