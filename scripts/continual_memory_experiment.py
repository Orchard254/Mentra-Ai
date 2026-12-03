"""Run a leakage-safe CPU comparison of shared and stable/adaptive memory."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import atomic_torch_save, file_sha256
from mentra.artifacts.language import atomic_json, load, restore_model, tokenizer_from_state
from mentra.data.documents import STAGES, load_documents, select, validate_documents, windows
from mentra.tokenization.bpe import digest
from mentra.memory.continual import (
    AdaptiveMemoryModel,
    SharedSmallModel,
    evaluate_windows,
    save_adapter,
    train_condition,
)


CONDITIONS = ("shared", "shared-replay", "stable-adaptive", "stable-adaptive-replay", "shared-small")


def _public_data(records: list[dict], tokenizer, stage: str, split: str, length: int):
    selected = select(records, split, (stage,))
    if not selected:
        raise ValueError(f"no {split} documents for stage {stage}")
    return windows(selected, tokenizer, length, split=split)


def _historical_data(records: list[dict], tokenizer, stage: str, split: str, length: int, receipts: set):
    candidates = select(records, split, (stage,))
    matched = [document for document in candidates
               if (document["id"], document["sha256"], split) in receipts]
    if not matched:
        raise ValueError(f"no exact historical {split} receipts for retention stage {stage}")
    return windows(matched, tokenizer, length, split=split)


def run(args) -> dict:
    if args.new_stage not in STAGES or not args.retention_stages:
        raise ValueError("new stage and at least one prior retention stage are required")
    if any(stage not in STAGES for stage in args.retention_stages):
        raise ValueError("unknown retention stage")
    if len(set(args.retention_stages)) != len(args.retention_stages):
        raise ValueError("retention stages must be unique")
    if any(STAGES.index(stage) >= STAGES.index(args.new_stage) for stage in args.retention_stages):
        raise ValueError("retention stages must precede the new stage")
    if (not set(args.conditions).issubset(CONDITIONS) or not args.conditions or
        len(set(args.conditions)) != len(args.conditions)):
        raise ValueError("unknown, empty or duplicated condition list")
    if not 0 <= args.replay_fraction <= 0.5:
        raise ValueError("replay fraction must be in [0, 0.5]")
    if any(condition.endswith("replay") for condition in args.conditions) and args.replay_fraction == 0:
        raise ValueError("replay conditions require a positive replay fraction")
    torch.set_num_threads(args.threads)
    state = load(args.checkpoint)
    base_sha = file_sha256(args.checkpoint)
    tokenizer = tokenizer_from_state(state)
    base = restore_model(state)
    records = validate_documents([document for filename in args.documents
                                  for document in load_documents(filename)])
    length = args.sequence_length or min(128, state["config"]["context_size"])
    if not 2 <= length <= state["config"]["context_size"]:
        raise ValueError("sequence length exceeds the accepted model context")
    exposed = set(state.get("curriculum_exposure", state["protocol"]["stages"]))
    if not set(args.retention_stages).issubset(exposed):
        raise ValueError("retention stages are not recorded in the base student's exposure")
    if args.new_stage in exposed:
        raise ValueError("new stage is already recorded in the base student's exposure")
    receipts = {(row[0], row[1], row[2]) for row in state["sources"]["receipts"]}
    new_train_records = select(records, "train", (args.new_stage,))
    new_dev_records = select(records, "development", (args.new_stage,))
    used_training = {(identity, sha) for identity, sha, split in receipts if split == "train"}
    if any((document["id"], document["sha256"]) in used_training for document in new_train_records):
        raise ValueError("new-stage training data overlaps previously trained sources")
    if any((document["id"], document["sha256"], "development") in receipts for document in new_dev_records):
        raise ValueError("new-stage development data was already recorded in the base checkpoint")
    new_train = _public_data(records, tokenizer, args.new_stage, "train", length)
    new_dev = _public_data(records, tokenizer, args.new_stage, "development", length)
    old_train_parts = [_historical_data(records, tokenizer, stage, "train", length, receipts)
                       for stage in args.retention_stages]
    old_dev = {stage: _historical_data(records, tokenizer, stage, "development", length, receipts)
               for stage in args.retention_stages}
    old_train = old_train_parts[0]
    if len(old_train_parts) > 1:
        old_train = type(old_train)(
            torch.cat([part.inputs for part in old_train_parts]),
            torch.cat([part.targets for part in old_train_parts]),
            tuple(identity for part in old_train_parts for identity in part.document_ids),
            digest([part.source_sha256 for part in old_train_parts]),
        )
    for document in select(records, "train", (args.new_stage, *args.retention_stages)):
        encoded = tokenizer.encode(document["text"], boundaries=True)
        if tokenizer.decode(encoded) != document["text"]:
            raise ValueError("selected training source does not round-trip through frozen tokenizer")
    before = {
        "new_stage": evaluate_windows(base, new_dev),
        "retention": {stage: evaluate_windows(base, data) for stage, data in old_dev.items()},
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "mentra-memory-comparison-v1",
        "status": "research_only_not_accepted",
        "base_checkpoint_sha256": base_sha,
        "base_weights_sha256": state["weights_sha256"],
        "tokenizer_sha256": tokenizer.sha256,
        "new_stage": args.new_stage,
        "retention_stages": list(args.retention_stages),
        "document_files": [str(path) for path in args.documents],
        "sequence_length": length,
        "steps": args.steps,
        "token_budget_per_step": args.batch_size * length,
        "replay_fraction": args.replay_fraction,
        "bottleneck": args.bottleneck,
        "before": before,
        "conditions": {},
        "limitations": [
            "public development splits only; this script does not open sealed examinations",
            "stable-adaptive condition freezes the accepted base and trains a residual adapter",
            "shared conditions update all base parameters; adapter and full-model capacity differ",
            "this tests memory preservation/adaptation, not autonomous identity discovery",
            "candidate weights are sidecars and are never promoted automatically",
        ],
    }
    for condition in args.conditions:
        torch.manual_seed(args.seed)
        model_base = copy.deepcopy(base)
        adaptive = condition.startswith("stable-adaptive")
        if adaptive:
            model = AdaptiveMemoryModel(model_base, args.bottleneck)
        elif condition == "shared-small":
            model = SharedSmallModel(model_base, args.shared_small_trainable)
        else:
            model = model_base
        use_replay = condition.endswith("replay")
        started = time.perf_counter()
        losses = train_condition(
            model, new_train, steps=args.steps, token_budget=args.batch_size * length,
            learning_rate=args.learning_rate, replay=old_train if use_replay else None,
            replay_fraction=args.replay_fraction if use_replay else 0.0, seed=args.seed,
        )
        elapsed = time.perf_counter() - started
        after_new = evaluate_windows(model, new_dev)
        after_old = {stage: evaluate_windows(model, data) for stage, data in old_dev.items()}
        candidate = output / f"{condition}.pt"
        if adaptive:
            adapter_sha = save_adapter(candidate, model, base_checkpoint_sha256=base_sha,
                                       tokenizer_sha256=tokenizer.sha256)
            candidate_kind = "adaptive_sidecar"
        else:
            payload = {
                "schema": "mentra-shared-candidate-v1",
                "base_checkpoint_sha256": base_sha,
                "base_weights_sha256": state["weights_sha256"],
                "tokenizer_sha256": tokenizer.sha256,
                "config": state["config"],
                "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            }
            atomic_torch_save(payload, candidate)
            adapter_sha = file_sha256(candidate)
            candidate_kind = "shared_small_candidate" if condition == "shared-small" else "full_model_candidate"
        report["conditions"][condition] = {
            "candidate": candidate.name,
            "candidate_sha256": adapter_sha,
            "candidate_kind": candidate_kind,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "first_train_loss": losses[0],
            "last_train_loss": losses[-1],
            "seconds": elapsed,
            "new_stage_after": after_new,
            "retention_after": after_old,
            "new_stage_loss_change": after_new["loss"] - before["new_stage"]["loss"],
            "retention_loss_change": {
                stage: after_old[stage]["loss"] - before["retention"][stage]["loss"]
                for stage in args.retention_stages
            },
        }
    atomic_json(report, output / "report.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--documents", required=True, nargs="+", help="one or more validated V2 documents JSONL files")
    parser.add_argument("--new-stage", required=True, choices=STAGES)
    parser.add_argument("--retention-stages", nargs="+", required=True, choices=STAGES)
    parser.add_argument("--output", required=True)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--bottleneck", type=int, default=16)
    parser.add_argument("--shared-small-trainable", type=int, default=8192,
                        help="trainable slice size for the 'shared-small' parameter-matched control")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--replay-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.threads) < 1:
        parser.error("steps, batch size and threads must be positive")
    result = run(args)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
