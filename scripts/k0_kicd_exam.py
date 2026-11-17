"""K0 exam on the larger templated KICD PP1/PP2 corpus.

Gathers all KICD train/development jsonl files, continues from the accepted F2
parent, and measures held-out next-token loss before/after on the KICD dev split.

Usage: python scripts/k0_kicd_exam.py [--steps 800]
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

KICD_ROOT = Path("datasets/curricula/english")
LITERACY = Path("datasets/curricula/english/pp1_pp2_foundational_literacy_v0.6.0/documents.jsonl")


def load_kicd() -> list[dict]:
    rows = []
    for folder in KICD_ROOT.glob("kicd_*_english_language_activities_v1.0.0"):
        for path in folder.rglob("*.jsonl"):
            if path.name.endswith("train.jsonl") or path.name.endswith("development.jsonl"):
                rows.extend(load_documents(path))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--output", default="output/foundation-official/k0-kicd")
    args = ap.parse_args()
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")

    parent = accepted(LEDGER)
    tokenizer = ByteBPE.load(TOKENIZER)
    kicd = load_kicd()
    kicd_train = [r for r in kicd if r["split"] == "train"]
    kicd_dev = [r for r in kicd if r["split"] == "development"]
    print(f"KICD records: train={len(kicd_train)} dev={len(kicd_dev)}")
    if not kicd_train or not kicd_dev:
        raise SystemExit("KICD split missing")

    before = next_token_metrics(restore_model(load(parent["checkpoint"])),
                                windows(kicd_dev, tokenizer, 128, split="development"))
    records = rebuild_copy_records() + load_documents(LITERACY) + kicd_train + kicd_dev
    stages = ("letters", "sentences")
    new_ids = tuple(sorted(r["id"] for r in kicd_train if r["stage"] in stages))
    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=128, batch_size=4, learning_rate=1e-3,
        eval_every=100, profile="foundation", stages=stages,
        lesson_id="V2/K0/kicd-language-activities", training_ids=new_ids,
        development_ids=(), answer_masked=False,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=1800.0,
    )
    result = continue_lesson(records, tokenizer, out, opts, LEDGER, RetentionPolicy())
    after = next_token_metrics(restore_model(load(result["checkpoint"])),
                               windows(kicd_dev, tokenizer, 128, split="development"))
    print(json.dumps({
        "kicd_train_docs": len(kicd_train), "kicd_dev_docs": len(kicd_dev),
        "new_skill_unseen_loss_before": round(before["loss"], 4),
        "new_skill_unseen_loss_after": round(after["loss"], 4),
        "improved": after["loss"] < before["loss"],
        "decision_status": result["decision"]["status"],
        "reasons": result["decision"]["reasons"],
        "rollback": result["rollback"],
        "accepted_checkpoint": result["accepted_checkpoint"],
    }, indent=2))


if __name__ == "__main__":
    main()
