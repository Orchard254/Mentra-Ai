"""Sequential S1->S2->S3 learned-composition experiment runner (research-only).

IMPLEMENTATION + DRY-RUN ONLY. This runner is NOT executed and performs NO
training and NO writes. ``--execute`` is rejected; separate authorization is
required before any experiment. No sealed exam is accessed; synthetic in-memory
data only. No accepted checkpoint, tokenizer, ledger, curriculum or source
registry is modified. ``compose_relation`` produces reference labels only.
"""
from __future__ import annotations

import argparse
import json
import sys

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from mentra.memory.compositional import CONDITIONS, N_SEEDS
from mentra.memory.sequential import SEEDS, dry_run
from mentra.memory.synthetic import generate_synthetic

DEFAULT_CHECKPOINT = "output/character-cvc-assembly-v1/seed-42/step-00000720.pt"


def verify_checkpoint_integrity(checkpoint: str, expected_sha256: str | None) -> dict:
    """Read-only fingerprint checks; weights_only load; base must remain unchanged."""
    file_hash = file_sha256(checkpoint)
    if expected_sha256 is not None and file_hash != expected_sha256:
        raise ValueError("checkpoint file SHA-256 mismatch")
    state = load(checkpoint, expected_sha256=expected_sha256)  # torch.load(weights_only=True) + strict schema
    model = restore_model(state)
    weights = weights_digest(model)
    if weights != state["weights_sha256"]:
        raise ValueError("restored weights_sha256 mismatch")
    tokenizer = tokenizer_from_state(state)
    if tokenizer.sha256 != state["tokenizer_sha256"]:
        raise ValueError("tokenizer_sha256 mismatch")
    return {
        "checkpoint": checkpoint, "file_sha256": file_hash, "weights_sha256": weights,
        "tokenizer_sha256": tokenizer.sha256, "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_schema": "mentra-byte-bpe-v2", "config_profile": state["config"]["profile"],
        "weights_only_load": True, "accepted_base_unchanged": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--checkpoint-sha256", default=None)
    parser.add_argument("--dry-run", action="store_true", default=True, help="default; no training/writes")
    parser.add_argument("--execute", action="store_true", help="REJECTED: requires separate authorization")
    parser.add_argument("--token-budget", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-stage-train", type=int, default=8)
    parser.add_argument("--per-stage-eval", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    args = parser.parse_args(argv)

    if args.execute:
        raise SystemExit("experiment execution requires separate authorization; refusing. Run with --dry-run.")
    if len(args.seeds) != N_SEEDS:
        raise SystemExit(f"exactly {N_SEEDS} paired seeds required")

    integrity = verify_checkpoint_integrity(args.checkpoint, args.checkpoint_sha256)
    dataset = generate_synthetic(per_stage_train=args.per_stage_train, per_stage_eval=args.per_stage_eval)
    report = dry_run(
        base_checkpoint_sha256=integrity["file_sha256"], tokenizer_sha256=integrity["tokenizer_sha256"],
        tokenizer_vocab_size=integrity["tokenizer_vocab_size"], base_weights_sha256=integrity["weights_sha256"],
        dataset=dataset, conditions=CONDITIONS, seeds=tuple(args.seeds), token_budget=args.token_budget,
        steps=args.steps, length=args.length, learning_rate=args.learning_rate,
    )
    out = {"integrity": integrity, "dry_run": report, "no_training": True, "no_writes": True, "no_sealed": True}
    json.dump(out, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
