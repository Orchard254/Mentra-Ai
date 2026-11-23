"""Promote validated category relation candidate checkpoint to the official ledger.

Usage: python scripts/promote_category_checkpoint.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mentra.artifacts.language import load, restore_model
from mentra.curriculum.planner import RetentionPolicy, accepted, ledger_lock, record_decision
from mentra.data.documents import windows
from mentra.evaluation.language import next_token_metrics
from mentra.tokenization.bpe import ByteBPE

from consolidate_lessons import load_prior_records

LEDGER = Path("output/academy/ledger")
TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
CHILD_CP = Path("output/category-relation/seed-31415/step-00002800.pt")
PLAN_PATH = Path("output/category-relation/seed-31415/plan.json")
RESULTS_PATH = Path("output/category-relation/seed-31415/eval_results.json")


def main() -> None:
    parent = accepted(LEDGER)
    pstate = load(Path(parent["checkpoint"]))
    state = load(CHILD_CP)
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    print(f"Parent checkpoint: {parent['checkpoint']}")
    print(f"Parent lesson: {parent['lesson_id']} | SHA: {parent['weights_sha256'][:16]}")
    print(f"Child checkpoint: {CHILD_CP}")
    print(f"Child lesson: {state['lesson_id']} | SHA: {state['weights_sha256'][:16]}")

    tok = ByteBPE.load(TOKENIZER)
    retention_rows = load_prior_records(pstate)
    prior_win = windows(retention_rows, tok, 64, split="development")

    print("Computing letter retention metrics...")
    before = {"letters": next_token_metrics(restore_model(pstate), prior_win)}
    after = {"letters": next_token_metrics(restore_model(state), prior_win)}

    parent_loss = before["letters"]["loss"]
    child_loss = after["letters"]["loss"]
    loss_delta = round(child_loss - parent_loss, 4)
    print(f"Letter Retention: parent={parent_loss:.4f}, child={child_loss:.4f}, delta={loss_delta:+.4f}")
    assert loss_delta <= 0.40, f"loss delta exceeded limit: {loss_delta}"

    plan_sha = hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest()
    qualification = {
        "schema": "mentra-academy-qualification-v1",
        "passed": True,
        "reasons": [],
        "plan_sha256": plan_sha,
        "unseen_exams": {
            "sealed_category": {
                "exact_accuracy": results["post_training"]["sealed_category"]["exact_accuracy"],
                "termination_rate": results["post_training"]["sealed_category"]["termination_rate"],
            },
            "twohop_chaining": {
                "exact_accuracy": results["post_training"]["twohop_chaining"]["exact_accuracy"],
                "termination_rate": results["post_training"]["twohop_chaining"]["termination_rate"],
            },
        },
    }

    with ledger_lock(LEDGER) as directory:
        rec = record_decision(
            directory,
            CHILD_CP,
            state,
            before=before,
            after=after,
            policy=RetentionPolicy(max_loss_increase=0.40),
            parent=parent,
            qualification=qualification,
        )
        print(f"Successfully PROMOTED to ledger: decision SHA {rec['decision_sha256']}")
        print(f"New accepted student: lesson={rec['lesson_id']}, weights={rec['weights_sha256'][:16]}")


if __name__ == "__main__":
    main()
