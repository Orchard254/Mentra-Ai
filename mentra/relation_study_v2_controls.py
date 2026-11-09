"""Training-free negative-control design and development baselines for V2.

No neural model, optimizer, loss, or terminal test evaluation. All controls are
limited to public TRAIN case keys or DEVELOPMENT (selection) rows. The public
reserved keys are never read for scoring.

The negative-control arm receives exactly the same inputs, example count, seed
and batch order as source training, but *only* its query targets are permuted
within (geometry, demonstration-count) strata. The permutation is seeded,
fixed across epochs, and preserves the exact per-class label histogram.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from random import Random

from mentra.relation_study_v2 import (
    DEMONSTRATION_COUNTS, SELECTION_GEOMETRIES, TRAIN_GEOMETRIES,
    make_case, split,
)
from mentra.relation_study_v2_trial import (
    SEEDS, STUDY, TrainCaseKey, train_keys,
)
from mentra.shared_relation_inducer import infer_relation


@dataclass(frozen=True)
class LabelControl:
    seed: int
    labels: dict[TrainCaseKey, int]
    label_sha256: str
    original_agreements: int
    total: int

    def for_key(self, key: TrainCaseKey) -> int:
        if not isinstance(key, TrainCaseKey):
            raise TypeError("TRAIN_KEY_REQUIRED")
        try:
            return self.labels[key]
        except KeyError as exc:
            raise PermissionError("NONTRAIN_KEY_NOT_IN_LABEL_CONTROL") from exc


def _geometries(phase: str) -> dict[tuple[str, int], tuple[tuple[tuple[int, int], ...], tuple[int, int]]]:
    if phase not in ("train", "selection"):
        raise PermissionError("NO_RESERVED_PHASE_FOR_GEOMETRY")
    pair = (split().train if phase == "train" else split().selection)[0]
    geoms = TRAIN_GEOMETRIES if phase == "train" else SELECTION_GEOMETRIES
    found = {}
    for geom in geoms:
        for n in DEMONSTRATION_COUNTS:
            c = make_case(phase, (*pair, 0), geom, n)
            found[(geom, n)] = (
                tuple((example.a, example.b) for example in c.demonstrations),
                c.query,
            )
    return found


def _target(key: TrainCaseKey, geometry: dict) -> int:
    if type(key.c) is not int or not 0 <= key.c < 12:
        raise ValueError("INVALID_SOURCE_CONSTANT")
    _, q = geometry[(key.geometry, key.demonstrations)]
    return (key.u * q[0] + key.v * q[1] + key.c) % 12


def shuffled_target_control(seed: int) -> LabelControl:
    """Deterministic, stratified, training-only permutation of query labels.

    Labels remain fixed for a train key in every epoch. No neural model is
    executed. The randomization is *not* a simple global class remapping,
    which a network could invert as easily as the original task.
    """
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("UNREGISTERED_EXPLORATORY_SEED")
    keys = train_keys()
    geometries = _geometries("train")
    groups = defaultdict(list)
    for key in keys:
        groups[(key.geometry, key.demonstrations)].append(key)
    labels = {}
    agrees = 0
    for (geom, n), members in sorted(groups.items()):
        truths = [_target(key, geometries) for key in members]
        # Every constant c occurs 12 times per coefficient pair -> uniform.
        if Counter(truths) != Counter({label: 108 for label in range(12)}):
            raise AssertionError("NONUNIFORM_BASE_LABELS_IN_CONTROL_STRATUM")
        candidate = list(truths)
        salt = f"{STUDY}|shuffled-target-v1|{seed}|{geom}|{n}"
        Random(int.from_bytes(sha256(salt.encode()).digest(), "big")).shuffle(candidate)
        if Counter(candidate) != Counter(truths):
            raise AssertionError("LABEL_DISTRIBUTION_CHANGED")
        agrees += sum(a == b for a, b in zip(truths, candidate))
        labels.update(zip(members, candidate))
    if len(labels) != len(keys):
        raise AssertionError("MISSING_OR_DUPLICATE_TRAIN_CONTROL_KEYS")
    # Safety check against a control accidentally preserving too many targets.
    if agrees > len(keys) * .15:
        raise AssertionError("CONTROL_HAS_TOO_MANY_ORIGINAL_LABELS")
    digest = sha256(bytes(labels[key] for key in keys)).hexdigest()
    return LabelControl(seed, labels, digest, agrees, len(keys))


def train_signature_memory() -> dict[tuple, int]:
    """Strong, non-parametric task memory over training-only input signatures.

    Signature contains the public demonstration coordinates and their outputs.
    We allow the lookup access to geometry identity as an upper bound on what
    a shortcut could infer from positions, but never the law coefficients.
    """
    geometries = _geometries("train")
    memory = {}
    for key in train_keys():
        demo_xy, query = geometries[(key.geometry, key.demonstrations)]
        outputs = tuple((key.u * a + key.v * b + key.c) % 12 for a, b in demo_xy)
        signature = (demo_xy, query, outputs)
        target = _target(key, geometries)
        prior = memory.get(signature)
        if prior is not None and prior != target:
            raise AssertionError("CONTRADICTORY_TRAIN_MEMORY_SIGNATURE")
        memory[signature] = target
    if len(memory) != 10368:
        raise AssertionError("TRAIN_SIGNATURE_NOT_UNIQUE")
    return memory


def development_baselines() -> dict:
    """Quantify non-neural controls on the development *selection* grid only.

    Reports familiar vs new geometry separately, never looks at public
    reserved laws, and never pretends a symbolic oracle is neural learning.
    """
    memory = train_signature_memory()
    selected = split().selection
    scores = {name: {group: [0, 0] for group in
             ("all", "familiar", "new", "three", "six")}
             for name in ("symbolic_oracle", "copy_last", "constant_zero", "mode_demo", "train_signature_lookup")}
    lookup_abstentions = 0
    cases = 0
    for u, v in selected:
        for c in range(12):
            for geom in SELECTION_GEOMETRIES:
                for n in DEMONSTRATION_COUNTS:
                    example = make_case("selection", (u, v, c), geom, n)
                    demos = example.demonstrations
                    oracle = infer_relation(demos).predict(*example.query)
                    mode = min(range(12), key=lambda z: (-sum(d.answer == z for d in demos), z))
                    sig = (tuple((d.a, d.b) for d in demos), example.query,
                           tuple(d.answer for d in demos))
                    retrieved = memory.get(sig)
                    if retrieved is None:
                        lookup_abstentions += 1
                    predictions = {
                        "symbolic_oracle": oracle,
                        "copy_last": demos[-1].answer,
                        "constant_zero": 0,
                        "mode_demo": mode,
                        "train_signature_lookup": retrieved,
                    }
                    groups = ("all", "familiar" if geom in ("g0", "g1") else "new",
                              "three" if n == 3 else "six")
                    for name, guess in predictions.items():
                        for group in groups:
                            scores[name][group][0] += int(guess == example.answer)
                            scores[name][group][1] += 1
                    cases += 1
    if cases != 1536 or any(s["all"][1] != cases for s in scores.values()):
        raise AssertionError("INCOMPLETE_DEVELOPMENT_BASELINE_GRID")
    return {
        "status": "TRAINING_FREE_DEVELOPMENT_BASELINES_NOT_NEURAL_RESULTS",
        "optimizer_steps": 0,
        "terminal_cases_evaluated": 0,
        "source_train_memory_entries": len(memory),
        "source_signature_lookup_abstentions": lookup_abstentions,
        "cases": cases,
        "scores": {
            name: {group: {"correct": right, "n": n,
                           "accuracy": right/n}
                   for group, (right, n) in group_counts.items()}
            for name, group_counts in scores.items()
        },
    }


if __name__ == "__main__":
    import json
    print(json.dumps(development_baselines(), sort_keys=True, indent=2))
