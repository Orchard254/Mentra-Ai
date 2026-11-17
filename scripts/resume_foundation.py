"""Resume a bounded foundation run from its last exact checkpoint.

Reconstructs the identical deterministic data prep and training options, then
uses the native exact-recovery path (same optimizer/data/RNG) to continue.

Usage:
    python scripts/resume_foundation.py <checkpoint.pt> --skill same_different --total-steps 600
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from foundation_experiment import TOKENIZER, load_skill, prepare, split_holdout

STAGES = ("letters", "sentences")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--skill", default="same_different")
    ap.add_argument("--total-steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=60)
    args = ap.parse_args()

    out = Path(args.checkpoint).parent
    tokenizer = ByteBPE.load(TOKENIZER)
    raw_train, raw_dev = load_skill(args.skill)
    core, holdout = split_holdout(raw_train)
    records = (
        [prepare(r["text"], r, "train", f"foundation:{args.skill}:train:v1") for r in core]
        + [prepare(r["text"], r, "development", f"foundation:{args.skill}:holdout:v1") for r in holdout]
        + [prepare(r["text"], r, "development", f"foundation:{args.skill}:officialdev:v1") for r in raw_dev]
    )
    opts = LanguageOptions(
        total_steps=args.total_steps, sequence_length=args.seq_len, batch_size=args.batch_size,
        eval_every=args.eval_every, profile="smoke", stages=STAGES,
        lesson_id=f"V2/Foundation/{args.skill}-fresh",
        training_ids=tuple(sorted(r["id"] for r in core)),
        development_ids=tuple(sorted(r["id"] for r in holdout)),
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=1800.0,
    )
    report = train(records, tokenizer, out, opts, resume_from=args.checkpoint)
    print(json.dumps({"status": report["status"], "step": report["step"],
                      "weights_sha256": report["weights_sha256"],
                      "checkpoint": report["checkpoint"],
                      "elapsed_seconds": round(report["elapsed_seconds"], 2),
                      "train_loss": [report["loss_history"][0]["train"]["loss"],
                                     report["loss_history"][-1]["train"]["loss"]]}, indent=2))


if __name__ == "__main__":
    main()
