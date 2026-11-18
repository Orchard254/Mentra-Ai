"""Train the sanitized KICD lessons from the active model, gated on unseen dev.

One ledger: output/academy/ledger/. Parent: checkpoints/mentra-v1.pt.
Each stage (k0 letters, k1 blending, k2 meaning) continues the accepted weights,
uses 15% replay + retention, and is accepted only if the preregistered unseen
exact-match exam passes. Research-only discipline: no test-item feedback.

Usage:
  python scripts/train_sanitized_lineage.py --stage k0 --steps 3000 --threshold 0.95
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.curriculum.planner import RetentionPolicy, accepted, ledger_lock, record_decision
from mentra.data.documents import load_documents, windows
from mentra.evaluation.language import next_token_metrics
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from kicd_stage_qualified import exam

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
DATA = Path("output/sanitize/converted")
OUTPUT = Path("output/academy/lessons")


def load_prior(stage):
    rows = []
    for s in ["k0", "k1", "k2"]:
        if s == stage:
            continue
        for split in ("train", "development"):
            p = DATA / s / f"{split}.jsonl"
            if p.exists():
                rows += load_documents(p)
    return rows


def load_parent_receipt_records(parent_state):
    """Load all sources referenced by the accepted parent so replay/retention resolve."""
    needed = {i for i, h, s in parent_state["sources"]["receipts"]}
    rows, seen = [], set()
    for f in Path("output/kicd-lineage").rglob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("id") in needed and d["id"] not in seen:
                seen.add(d["id"])
                rows.append(d)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["k0", "k1", "k2"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--output", default=str(OUTPUT))
    args = ap.parse_args()

    out = Path(args.output) / args.stage
    if (out / "result.json").exists():
        raise SystemExit(f"already done: {out}")
    out.mkdir(parents=True, exist_ok=True)

    tok = ByteBPE.load(TOKENIZER)
    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])
    tr = load_documents(DATA / args.stage / "train.jsonl")
    dv = load_documents(DATA / args.stage / "development.jsonl")
    if not tr or not dv:
        raise SystemExit("empty train/dev for stage")
    prior = load_prior(args.stage)
    parent_records = load_parent_receipt_records(pstate)
    # Dedup by normalized text. Parent receipt records are authoritative (they
    # must stay present for receipt checks); drop any NEW record that collides
    # with them, then dedup the remainder.
    import unicodedata
    def nkey(t):
        return " ".join(unicodedata.normalize("NFKC", t).casefold().split())
    parent_keys = {nkey(r["text"]) for r in parent_records + prior}
    tr = [r for r in tr if nkey(r["text"]) not in parent_keys]
    dv = [r for r in dv if nkey(r["text"]) not in parent_keys]
    seen = set()
    deduped = []
    for r in parent_records + prior + tr + dv:
        k = nkey(r["text"])
        if k not in seen:
            seen.add(k)
            deduped.append(r)
    records = deduped

    old_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "train"}))
    retention_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))
    origin = {**pstate, "replay_ids": old_ids, "retention_ids": retention_ids,
              "parent": {"sha256": parent["checkpoint_sha256"], "weights_sha256": parent["weights_sha256"],
                         "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}

    lesson_id = f"V2/KICD/{args.stage.upper()}/sanitized"
    plan = {"schema": "mentra-academy-qualification-plan-v1", "lesson_id": lesson_id,
            "stage": args.stage, "threshold": args.threshold, "steps": args.steps,
            "profile": "foundation", "answer_masked": True,
            "data": str(DATA), "parent": parent["lesson_id"],
            "train_count": len(tr), "dev_count": len(dv)}
    plan_sha = __import__("hashlib").sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8, learning_rate=1e-3,
        eval_every=max(200, args.steps // 10), profile="foundation", stages=("letters",),
        lesson_id=lesson_id, training_ids=tuple(r["id"] for r in tr),
        development_ids=tuple(r["id"] for r in dv), answer_masked=True,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0,
    )
    report = train(records, tok, out, opts, _continuation=origin)
    state = load(report["checkpoint"])
    unseen = exam(restore_model(state), tokenizer_from_state(state), dv)

    passed = unseen["exact_accuracy"] >= args.threshold and unseen["termination_rate"] >= 1.0
    qual = {"schema": "mentra-academy-qualification-v1", "passed": passed,
            "reasons": [] if passed else ["unseen_below_threshold"],
            "plan_sha256": plan_sha, "unseen_exact_accuracy": unseen["exact_accuracy"],
            "unseen_termination_rate": unseen["termination_rate"]}

    prior_dev = [r for r in records if r["id"] in retention_ids]
    if prior_dev:
        pw = windows(prior_dev, tok, 64, split="development")
        before = {"letters": next_token_metrics(restore_model(pstate), pw)}
        after = {"letters": next_token_metrics(restore_model(state), pw)}
    else:
        before = after = {}
    with ledger_lock(LEDGER) as directory:
        dec = record_decision(directory, report["checkpoint"], state, before=before,
                              after=after, policy=RetentionPolicy(), parent=parent, qualification=qual)

    result = {"stage": args.stage, "lesson_id": lesson_id, "checkpoint": report["checkpoint"],
              "weights_sha256": state["weights_sha256"], "step": report["step"],
              "unseen": unseen, "threshold": args.threshold, "exam_passed": passed,
              "ledger_status": dec["status"], "ledger_reasons": dec.get("reasons", []),
              "parent": parent["lesson_id"]}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("stage", "threshold", "exam_passed", "ledger_status")}, indent=2))
    print("unseen:", unseen["exact_accuracy"], "term:", unseen["termination_rate"])


if __name__ == "__main__":
    main()
