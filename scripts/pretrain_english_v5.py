#!/usr/bin/env python3
"""Train a fresh Mentra foundation model on an English pretraining corpus (V5 or V6). No parent checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from mentra.artifacts.language import stable_weights_digest
from mentra.data.pretraining import holdout_curriculum_development, load_english_archive
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / "pretraining/english_v6/english_pretraining_corpus_v6.zip"
TOKENIZER_PATH = ROOT / "tests/fixtures/mentra-frozen-tokenizer.json"
TOKENIZER_SHA256 = "fd7a416bbdeec0f48daf3fcd79182ee066c92808ff92535737dd078c3dd8c534"


def verify_tokenizer(path: Path) -> ByteBPE:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != TOKENIZER_SHA256:
        raise ValueError(f"standalone Mentra tokenizer fixture hash mismatch: {actual}")
    tokenizer = ByteBPE.load(path)
    if tokenizer.vocab_size != 4096:
        raise ValueError(f"expected 4096 tokenizer IDs, got {tokenizer.vocab_size}")
    return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=None,
                        help="defaults to output/pretraining/english-v<corpus version>-adaptive")
    parser.add_argument("--steps", type=int, default=10000, help="maximum optimizer steps; validation early stopping usually ends earlier")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--max-runtime-seconds", type=float, default=10800)
    parser.add_argument("--languages", default="en",
                        help="comma-separated language tags to train on, or 'all' to keep every language")
    parser.add_argument("--curriculum-development-fraction", type=float, default=0.1,
                        help="fraction of curriculum train documents held out for development; 0 disables")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; enable a Colab GPU runtime.")
    archive_hash = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    records = load_english_archive(args.archive)
    version = records[0]["version"]
    excluded_by_language = 0
    if args.languages.strip().lower() != "all":
        wanted = {part.strip() for part in args.languages.split(",") if part.strip()}
        kept = [row for row in records if row["language"] in wanted]
        excluded_by_language = len(records) - len(kept)
        records = kept
    records = holdout_curriculum_development(records, fraction=args.curriculum_development_fraction)
    output = args.output or ROOT / f"output/pretraining/english-v{version.split('.')[0]}-adaptive"
    tokenizer = verify_tokenizer(TOKENIZER_PATH)
    config = LanguageConfig.foundation()

    # The dry run proves a fresh model can be initialized without a checkpoint.
    torch.manual_seed(42)
    fresh_model = LanguageModel(config)
    initial_weights_sha256 = stable_weights_digest(fresh_model.state_dict())
    parameter_count = fresh_model.parameter_count()
    del fresh_model

    summary = {
        "status": "dry_run_passed" if args.dry_run else "ready_to_train",
        "initialization": "random_from_scratch",
        "accepted_checkpoint_loaded": False,
        "accepted_ledger_read_or_modified": False,
        "model_profile": "foundation",
        "model_config": config.__dict__,
        "model_parameters": parameter_count,
        "initial_weights_sha256_seed42_probe": initial_weights_sha256,
        "corpus_version": version,
        "languages": sorted({row["language"] for row in records}),
        "excluded_by_language": excluded_by_language,
        "curriculum_development_fraction": args.curriculum_development_fraction,
        "archive_sha256": archive_hash,
        "tokenizer_sha256": tokenizer.sha256,
        "tokenizer_artifact": str(TOKENIZER_PATH.relative_to(ROOT)),
        "tokenizer_policy": "reuse frozen standalone tokenizer; no neural weights reused",
        "splits": {name: sum(row["split"] == name for row in records)
                   for name in ("train", "development", "sealed")},
        "training_stream": "main corpus text only; worked-reasoning auxiliary stream excluded",
        "test_policy": "sealed; never used for tokenizer, optimization or development evaluation",
    }
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return

    options = LanguageOptions(
        total_steps=args.steps,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        profile="foundation",
        device=args.device,
        stages=("paragraphs",),
        lesson_id=f"pretraining/english-v{version}",
        allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=args.max_runtime_seconds,
        early_stopping_patience=10,
        early_stopping_min_delta=0.001,
        lr_plateau_patience=3,
        lr_plateau_factor=0.5,
        min_learning_rate=1e-5,
        replay_percent=0,
    )
    report = train(records, tokenizer, output, options)
    report["initialization"] = "random_from_scratch"
    report["accepted_checkpoint_loaded"] = False
    report["accepted_ledger_read_or_modified"] = False
    report["archive_sha256"] = archive_hash
    report["tokenizer_sha256"] = tokenizer.sha256
    report["tokenizer_policy"] = "reuse frozen standalone tokenizer; no neural weights reused"
    report["training_stream"] = "main corpus text only; worked-reasoning auxiliary stream excluded"
    (output / "pretraining_receipt.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "completed_candidate_only", **report}, indent=2, default=str))


if __name__ == "__main__":
    main()
