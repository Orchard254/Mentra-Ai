"""Strict paired CPU *data* handoff. No optimizer, gradients, or model scoring.

Source and target-shuffled candidate arms see identical canonical inputs and
case order. Only query targets differ. Selection and public reserved laws are
never materialized here. This proves tensor isolation, not learned transfer.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

from mentra.relation_study_v2_controls import LabelControl, shuffled_target_control
from mentra.relation_study_v2_tensors import InferenceBatch, make_inference_batch
from mentra.relation_study_v2_trial import (
    SEEDS, TrainCaseKey, canonical_train_case, planned_batches,
)


def _digest(items: bytes) -> str:
    return sha256(items).hexdigest()


@dataclass(frozen=True)
class PairedInputBatch:
    """Public model access is restricted to two feature tensors only."""
    batch: InferenceBatch
    negative_targets: object
    keys: tuple[TrainCaseKey, ...]
    seed: int
    epoch: int

    def model_inputs(self):
        return self.batch.model_inputs()

    def source_targets(self):
        return self.batch.reference_targets()

    def corrupted_targets(self):
        return self.negative_targets


def _make_pair(
    keys: tuple[TrainCaseKey, ...], seed: int, epoch: int, control: LabelControl
) -> PairedInputBatch:
    """Internal materializer. Always called on verified planned batches."""
    if (not isinstance(keys, tuple) or len(keys) != 64 or
            len({key.demonstrations for key in keys}) != 1):
        raise AssertionError("INVALID_PAIRED_BATCH_SHAPE")
    if control.seed != seed:
        raise AssertionError("CORRUPTION_SEED_MISMATCH")
    rows = tuple(canonical_train_case(key) for key in keys)
    original = make_inference_batch(rows, phase="train")
    import torch
    negative = torch.tensor([control.for_key(key) for key in keys], dtype=torch.long)
    real_targets = original.reference_targets()
    if (negative.shape != real_targets.shape or negative.dtype != real_targets.dtype
            or any(row.answer != int(real_targets[i]) for i, row in enumerate(rows))):
        raise AssertionError("BAD_PAIRED_TARGET_TENSORS")
    features, query = original.model_inputs()
    if features.shape != (64, keys[0].demonstrations, 3) or query.shape != (64, 2):
        raise AssertionError("WRONG_MODEL_INPUT_SHAPE")
    # Never swap demonstration outputs, pass task IDs, or mask the source labels.
    return PairedInputBatch(original, negative, keys, seed, epoch)


def paired_epoch(seed: int, epoch: int):
    """Yield matched *candidate* input batches; no training performed."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("UNREGISTERED_PAIRED_SEED")
    if type(epoch) is not int or not 0 <= epoch < 8:
        raise ValueError("UNREGISTERED_PAIRED_EPOCH")
    planned = planned_batches(seed, epoch)
    control = shuffled_target_control(seed)
    for keys in planned:
        yield _make_pair(keys, seed, epoch, control)


def paired_epoch_audit(seed: int = 5201, epoch: int = 0) -> dict:
    """Full 162-batch provenance/digest audit, no model or gradient calls."""
    visited: set[TrainCaseKey] = set()
    strata_truths = Counter()
    strata_negative = Counter()
    changed = 0
    tensor_input_hash = sha256()
    ordered_key_hash = sha256()
    n_batches = 0
    n_rows = 0
    demo_hist = Counter()
    for materialized in paired_epoch(seed, epoch):
        features, query = materialized.model_inputs()
        true = materialized.source_targets()
        corrupt = materialized.corrupted_targets()
        n_batches += 1
        n_rows += len(materialized.keys)
        count = features.shape[1]
        demo_hist[count] += len(materialized.keys)
        if not (len(materialized.keys) == len(set(materialized.keys)) == 64):
            raise AssertionError("DUPLICATED_KEYS_WITHIN_BATCH")
        for i, key in enumerate(materialized.keys):
            if key in visited:
                raise AssertionError("DUPLICATED_KEYS_ACROSS_BATCHES")
            visited.add(key)
            real, negative = int(true[i]), int(corrupt[i])
            if not 0 <= real < 12 or not 0 <= negative < 12:
                raise AssertionError("INVALID_TARGET_DOMAIN")
            strata_truths[(key.geometry, key.demonstrations, real)] += 1
            strata_negative[(key.geometry, key.demonstrations, negative)] += 1
            changed += int(real != negative)
            ordered_key_hash.update(f"{key.u},{key.v},{key.c},{key.geometry},{key.demonstrations}|".encode())
        # Model inputs are precisely these two tensors for BOTH proposed arms.
        tensor_input_hash.update(features.numpy().tobytes())
        tensor_input_hash.update(query.numpy().tobytes())
    if n_batches != 162 or n_rows != 10368 or len(visited) != n_rows:
        raise AssertionError("INCOMPLETE_PAIRED_EPOCH")
    if demo_hist != Counter({3: 5184, 6: 5184}):
        raise AssertionError("DEMONSTRATION_COUNT_IMBALANCE")
    if strata_truths != strata_negative:
        raise AssertionError("CORRUPTED_CLASS_MARGINAL_MISMATCH")
    if (len(strata_truths) != 96 or
            any(value != 108 for value in strata_truths.values())):
        raise AssertionError("EXPECTED_PER_CLASS_SUPPORT_CHANGED")
    if changed <= 0:
        raise AssertionError("NEGATIVE_CONTROL_DID_NOT_CORRUPT_LABELS")
    return {
        "status": "FULL_PAIRED_EPOCH_DATA_PREFLIGHT_PASS",
        "seed": seed,
        "epoch": epoch,
        "source_and_corruption_inputs_identical_by_construction": True,
        "source_and_corruption_case_order_identical": True,
        "proposed_batches": n_batches,
        "proposed_case_presentations": n_rows,
        "distinct_train_cases": len(visited),
        "demo_count_histogram": dict(sorted(demo_hist.items())),
        "class_histograms_match_across_8_strata": True,
        "different_query_target_labels": changed,
        "input_tensors_sha256": tensor_input_hash.hexdigest(),
        "ordered_case_keys_sha256": ordered_key_hash.hexdigest(),
        "optimizer_steps_executed": 0,
        "model_forward_calls": 0,
        "training_authorized": False,
        "terminal_examples_evaluated": 0,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(paired_epoch_audit(), sort_keys=True, indent=2))
