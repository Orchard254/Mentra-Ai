"""Continue the accepted student onto any curriculum corpus via the ledger gate.

Usage:
    python scripts/foundation_stage.py --name k1 --data <one-or-more jsonl> --steps 800
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mentra.artifacts.language import load, restore_model
from mentra.curriculum.planner import RetentionPolicy, accepted
from mentra.data.documents import load_documents, windows
from mentra.evaluation.language import next_token_metrics
from mentra.tokenization.bpe import ByteBPE
from mentra.training.continuation import continue_lesson
from mentra.training.language import LanguageOptions

from k0_official import LEDGER, TOKENIZER, rebuild_copy_records

LITERACY = Path("datasets/curricula/english/pp1_pp2_foundational_literacy_v0.6.0/documents.jsonl")
KICD = Path("datasets/curricula/english/kicd_pp1_pp2_language_activities_v1.0.0")


def kicd_records() -> list[dict]:
    rows = []
    for path in KICD.rglob("*.jsonl"):
        if path.name.endswith("train.jsonl") or path.name.endswith("development.jsonl"):
            rows.extend(load_documents(path))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--include-kicd", action="store_true")
    ap.add_argument("--output", default="output/foundation-official")
    args = ap.parse_args()

    out = Path(args.output) / args.name
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")

    parent = accepted(LEDGER)
    tokenizer = ByteBPE.load(TOKENIZER)
    corpus: list[dict] = []
    for d in args.data:
        corpus.extend(load_documents(d))
    if args.include_kicd:
        corpus.extend(kicd_records())
    train_rows = [r for r in corpus if r["split"] == "train"]
    dev_rows = [r for r in corpus if r["split"] == "development"]
    if not train_rows or not dev_rows:
        raise SystemExit(f"corpus missing train/dev: train={len(train_rows)} dev={len(dev_rows)}")

    before = next_token_metrics(restore_model(load(parent["checkpoint"])),
                                windows(dev_rows, tokenizer, 128, split="development"))
    records = rebuild_copy_records() + load_documents(LITERACY) + kicd_records() + corpus
    stages = ("letters", "sentences", "stories")
    new_ids = tuple(sorted(r["id"] for r in train_rows if r["stage"] in stages))
    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=128, batch_size=4, learning_rate=1e-3,
        eval_every=100, profile="foundation", stages=stages,
        lesson_id=f"V2/{args.name.upper()}/curriculum", training_ids=new_ids,
        development_ids=(), answer_masked=False,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=1800.0,
    )
    result = continue_lesson(records, tokenizer, out, opts, LEDGER, RetentionPolicy())
    after = next_token_metrics(restore_model(load(result["checkpoint"])),
                               windows(dev_rows, tokenizer, 128, split="development"))
    print(json.dumps({
        "stage": args.name, "train_docs": len(train_rows), "unseen_dev_docs": len(dev_rows),
        "unseen_loss_before": round(before["loss"], 4),
        "unseen_loss_after": round(after["loss"], 4),
        "improved": after["loss"] < before["loss"],
        "decision_status": result["decision"]["status"], "reasons": result["decision"]["reasons"],
        "rollback": result["rollback"], "accepted_checkpoint": result["accepted_checkpoint"],
    }, indent=2))


if __name__ == "__main__":
    main()
