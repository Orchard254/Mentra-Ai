"""Drive K0 from the officially accepted F2 parent via continue_lesson.

Uses the native ledger gate: parent weights, 15% replay, retention before/after,
and a recorded accept/reject decision.

Usage:
    python scripts/k0_official.py [--steps 800]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from mentra.curriculum.planner import RetentionPolicy, accepted
from mentra.data.documents import load_documents
from mentra.tokenization.bpe import ByteBPE
from mentra.training.continuation import continue_lesson
from mentra.training.language import LanguageOptions

from copy_capability_test import ALPHABET, make

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
K0 = Path("datasets/curricula/english/pp1_pp2_foundational_literacy_v0.6.0/documents.jsonl")
LEDGER = Path("output/foundation-official/ledger")


def rebuild_copy_records() -> list[dict]:
    rng = random.Random(1701)
    strings = set()
    while len(strings) < 3000 + 400:
        strings.add("".join(rng.choice(ALPHABET) for _ in range(4)))
    strings = sorted(strings)
    return make(strings[:3000], "train") + make(strings[3000:], "development")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--output", default="output/foundation-official/k0")
    args = ap.parse_args()

    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")

    accepted(LEDGER)  # verify parent before any work
    tokenizer = ByteBPE.load(TOKENIZER)
    records = rebuild_copy_records() + load_documents(K0)
    stages = ("letters", "sentences")
    new_ids = tuple(sorted(r["id"] for r in records
                           if r["id"].startswith("academy-")
                           and r["split"] == "train" and r["stage"] in stages))
    if not new_ids:
        raise SystemExit("no K0 train sources in allowed stages")

    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=128, batch_size=4, learning_rate=1e-3,
        eval_every=100, profile="foundation", stages=stages,
        lesson_id="V2/K0/foundational-literacy", training_ids=new_ids,
        development_ids=(), answer_masked=False,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=1800.0,
    )
    result = continue_lesson(records, tokenizer, out, opts, LEDGER, RetentionPolicy())
    print(json.dumps({
        "status": result["status"], "checkpoint": result["checkpoint"],
        "step": result["step"], "weights_sha256": result["weights_sha256"],
        "decision_status": result["decision"]["status"],
        "reasons": result["decision"]["reasons"],
        "accepted_checkpoint": result["accepted_checkpoint"],
        "rollback": result["rollback"],
        "retention_before": result["retention_before"],
        "retention_after": result["retention_after"],
    }, indent=2))


if __name__ == "__main__":
    main()
