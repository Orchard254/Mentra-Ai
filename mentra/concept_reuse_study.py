"""Public synthetic Concept Reuse V1 comparison; read-only evaluation labels.

The teacher functions in this file are inaccessible to the transfer learner.
Concept pretraining, new-target observation and held-out evaluation use three
DISJOINT input partitions. No neural optimizer, example storage or Foundation.
Do not present these synthetic results as evidence of semantic understanding.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import product
import json

from mentra.concept_composition import EvolvingConcept, StreamingConceptComposer
from mentra.concept_reuse import ConceptReuseLearner, FrozenSource

FEATURES = tuple("abcdefgh")
SOURCE_TASKS = (
    ("concept_parity_abc", lambda x: bool(x[0] ^ x[1] ^ x[2])),
    ("concept_parity_efg", lambda x: bool(x[4] ^ x[5] ^ x[6])),
    ("concept_parity_beh", lambda x: bool(x[1] ^ x[4] ^ x[7])),
)
TARGET_TASKS = (
    ("target_combine_and", lambda x: SOURCE_TASKS[0][1](x) and x[3]),
    ("target_combine_xor", lambda x: SOURCE_TASKS[0][1](x) != x[7]),
)
DEVELOPMENT_SEEDS = (6801, 6802, 6803)
REPLICATION_SEEDS = (7301, 7302, 7303, 7304, 7305)
CHECKPOINTS = (16, 24, 32, 40, 48)
SPLIT_TAG = "MENTRA_CONCEPT_REUSE_SPLIT_V1|2026-11-09"


def split(seed: int):
    if type(seed) is not int or seed not in DEVELOPING_SEED_SET:
        raise ValueError("UNREGISTERED_CONCEPT_REUSE_SEED")
    universe = tuple(product((False, True), repeat=8))
    ordered = tuple(sorted(universe, key=lambda x: sha256(
        (f"{SPLIT_TAG}|{seed}|" + "".join("1" if b else "0" for b in x))
        .encode("utf-8")).hexdigest()))
    source, target1, target2, development = (
        ordered[:80], ordered[80:128], ordered[128:176], ordered[176:])
    if (len(set(source + target1 + target2 + development)) != 256 or
            any(len(chunk) != expected for chunk, expected in
                zip((source, target1, target2, development), (80, 48, 48, 80)))):
        raise AssertionError("REUSE_EXPERIENCE_PARTITIONS_NOT_DISJOINT")
    return source, target1, target2, development


DEVELOPING_SEED_SET = frozenset(DEVELOPMENT_SEEDS + REPLICATION_SEEDS)


def teach_sources(examples):
    learned = []
    for name, teacher_fn in SOURCE_TASKS:
        model = EvolvingConcept(name, FEATURES)
        for x in examples:
            model.observe(x, teacher_fn(x))
        frozen = FrozenSource(model)
        learned.append(frozen)
    return tuple(learned)


def _score(model, cases, teacher):
    correct, covered = 0, 0
    for x in cases:
        y = model.predict(x)
        if y is not None:
            covered += 1
            correct += int(y == teacher(x))
    return {"correct": correct, "covered": covered, "n": len(cases),
            "coverage": covered / len(cases),
            "selective_accuracy": correct / covered if covered else None,
            "full_grid_fraction": correct / len(cases)}


def _source_score(source, cases, oracle):
    correct = sum(source.predict(x) == oracle(x) for x in cases)
    return {"correct": correct, "n": len(cases)}


def run_seed(seed: int) -> dict:
    source_training, target1, target2, heldout = split(seed)
    sources = teach_sources(source_training)
    snapshot = [s.fingerprint for s in sources]
    controls = []
    entries = []
    retained_models = []
    observed_target_keys = set()
    for (name, target_fn), examples in zip(TARGET_TASKS, (target1, target2)):
        reuse = ConceptReuseLearner(name, sources)
        wrong = ConceptReuseLearner(name + "_unrelated_control", sources[1:])
        scratch = StreamingConceptComposer(name + "_scratch", FEATURES,
                       max_arity=4, min_context_support=2, min_observations=16)
        snapshots = []
        first_full = {"reuse": None, "wrong_source": None, "scratch": None}
        for n, x in enumerate(examples, 1):
            if x in observed_target_keys:
                raise AssertionError("REPLAYED_PRIOR_TARGET_VECTOR")
            label = target_fn(x)
            reuse.observe(x, label)
            wrong.observe(x, label)
            scratch.observe(x, label)
            if n in CHECKPOINTS:
                metrics = {"reuse": _score(reuse, heldout, target_fn),
                           "wrong_source": _score(wrong, heldout, target_fn),
                           "scratch": _score(scratch, heldout, target_fn)}
                for arm, metric in metrics.items():
                    if metric["correct"] == len(heldout) and first_full[arm] is None:
                        first_full[arm] = n
                snapshots.append({"target_examples": n,
                                  "scores": metrics,
                                  "selected_definition": reuse.define()})
            observed_target_keys.add(x)
        state = reuse.export_state()
        restored = ConceptReuseLearner.from_state(state)
        if restored.define() != reuse.define() or any(
                restored.predict(x) != reuse.predict(x) for x in heldout):
            raise AssertionError("REUSED_KNOWLEDGE_SNAPSHOT_ROUNDTRIP_FAILED")
        retained_models.append((name, reuse, tuple(reuse.predict(x) for x in heldout),
                                sha256(json.dumps(reuse.export_state(), sort_keys=True).encode()).hexdigest()))
        entries.append({"target": name, "target_examples_seen": len(examples),
                        "first_full_heldout_checkpoint": first_full,
                        "fixed_checkpoints": snapshots,
                        "target_summary": reuse.state_summary(),
                        "raw_examples_in_learner": 0})
    for name, m, retained_predictions, state_hash in retained_models:
        if (tuple(m.predict(x) for x in heldout) != retained_predictions or
                sha256(json.dumps(m.export_state(), sort_keys=True).encode()).hexdigest() != state_hash):
            raise AssertionError("EARLIER_TARGET_KNOWLEDGE_WAS_CHANGED")
    if [s.fingerprint for s in sources] != snapshot:
        raise AssertionError("FROZEN_PREVIOUS_SKILLS_CHANGED")
    for src, (name, fn) in zip(sources, SOURCE_TASKS):
        src.verify_unchanged()
        controls.append({"source": name,
                         "pretraining_label_exposures": len(source_training),
                         "unseen_rows_scored": _source_score(
                             src, target1 + target2 + heldout, fn)})
    return {"seed": seed, "source_tasks": controls,
            "target_tasks": entries,
            "old_source_retained_exact_snapshot": True,
            "earlier_target_remained_unmodified_after_next_target": True,
            "no_prior_target_rows_replayed": True,
            "label_exposures": {
                "source_pretraining_all_three": 3*len(source_training),
                "source_pretraining_useful_one": len(source_training),
                "new_target1": len(target1),
                "new_target2": len(target2),
                "three_sources_plus_two_targets": 3*len(source_training)+len(target1)+len(target2),
                "useful_source_plus_two_targets": len(source_training)+len(target1)+len(target2),
                "independent_scratch_two_targets_at_cap": len(target1)+len(target2)},
            "hypothesis_state_is_bounded_and_not_example_library": True}


def audit(seeds=DEVELOPMENT_SEEDS) -> dict:
    if not isinstance(seeds, tuple) or not seeds or any(
            type(seed) is not int or seed not in DEVELOPING_SEED_SET for seed in seeds):
        raise ValueError("INVALID_STUDY_SEED_GROUP")
    if len(set(seeds)) != len(seeds):
        raise ValueError("DUPLICATED_STUDY_SEED")
    rows = [run_seed(s) for s in seeds]
    return {"study": "MENTRA_CONCEPT_REUSE_V1_SYNTHETIC_PUBLIC_FEASIBILITY",
            "status": "DEVELOPMENTAL_NOT_SEALED_OR_REAL_WORLD_MEANING",
            "seeds": list(seeds), "rows": rows,
            "source_feature_and_goal_labels_only_teacher_side": True,
            "feature_vocabulary_and_compositional_grammar_predefined": True,
            "target_model_selects_prior_concept_from_multiple_sources": True,
            "previous_target_examples_replayed": 0,
            "neural_training_or_optimizer_steps": 0,
            "foundation_v1_changed": False,
            "no_unobserved_feature_discovery": True,
            "comparison_caveats": (
                "Reuse receives a frozen learned feature and searches 24 two-feature "
                "source/property combinations; raw scratch searches up-to-four-feature "
                "Boolean rules. Capacities and accumulated pretraining costs differ. "
                "All source labels are externally supplied, all evaluation spaces "
                "are finite, and development was used to design the study. "
                "Every prior-source pretraining label must be counted cumulatively.")}


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--replication", action="store_true")
    args=p.parse_args()
    print(json.dumps(audit(REPLICATION_SEEDS if args.replication else DEVELOPMENT_SEEDS),
                     sort_keys=True, indent=2))
