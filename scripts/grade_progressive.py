"""Grade-progressive curriculum: PP1 -> PP2 -> G1 -> G2 -> G3.

Each grade is a bounded lesson on the sanitized data restricted to source
records of that grade, continuing the accepted student with 15% replay and
retention. Gated on an unseen exact-match exam (95% bar) via the ledger.

Usage:
  python scripts/grade_progressive.py --stage k0 --grade pp1
  python scripts/grade_progressive.py --stage k0 --grade pp2
  ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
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
OUTPUT = Path("output/academy/grades")
GRADES = ["pp1", "pp2", "g1", "g2", "g3"]


def grade_of(record):
    m = re.match(r"kicd-(pp1|pp2|g\d+)-", record.get("source_record_id", ""))
    return m.group(1) if m else None


def load_all_sources():
    rows = []
    for s in ["k0", "k1", "k2"]:
        for split in ("train", "development"):
            p = DATA / s / f"{split}.jsonl"
            if p.exists():
                rows += load_documents(p)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["k0", "k1", "k2"])
    ap.add_argument("--grade", required=True, choices=GRADES)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--threshold", type=float, default=0.95)
    args = ap.parse_args()

    out = OUTPUT / args.stage / args.grade
    if (out / "result.json").exists():
        raise SystemExit(f"already done: {out}")
    out.mkdir(parents=True, exist_ok=True)

    tok = ByteBPE.load(TOKENIZER)
    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])

    all_rows = load_all_sources()
    # Current-grade records are the lesson; all other grade records are replay/retention.
    cur = [r for r in all_rows if grade_of(r) == args.grade and f":{args.stage}:" in r["family"]]
    tr = [r for r in cur if r["split"] == "train"]
    dv = [r for r in cur if r["split"] == "development"]
    other = [r for r in all_rows if grade_of(r) != args.grade]

    # Keep parent receipts present; dedup by normalized text with parent authoritative.
    import unicodedata
    def nkey(t): return " ".join(unicodedata.normalize("NFKC", t).casefold().split())
    needed = {i for i, h, s in pstate["sources"]["receipts"]}
    parent_rows = []
    for f in Path("output/kicd-lineage").rglob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("id") in needed:
                parent_rows.append(d)
    pkeys = {nkey(r["text"]) for r in parent_rows + other}
    tr = [r for r in tr if nkey(r["text"]) not in pkeys]
    dv = [r for r in dv if nkey(r["text"]) not in pkeys]
    if not tr or not dv:
        raise SystemExit(f"insufficient current-grade data: train={len(tr)} dev={len(dv)}")

    old_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "train"}))
    retention_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))
    origin = {**pstate, "replay_ids": old_ids, "retention_ids": retention_ids,
              "parent": {"sha256": parent["checkpoint_sha256"], "weights_sha256": parent["weights_sha256"],
                         "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}

    lesson_id = f"V2/KICD/{args.stage.upper()}/{args.grade.upper()}"
    plan = {"schema": "mentra-academy-qualification-plan-v1", "lesson_id": lesson_id,
            "stage": args.stage, "grade": args.grade, "threshold": args.threshold,
            "steps": args.steps, "profile": "foundation", "answer_masked": True,
            "train_count": len(tr), "dev_count": len(dv)}
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    records = parent_rows + other + tr + dv
    # global dedup by id and normalized text (parent authoritative)
    seen_ids, seen_txt, dedup = set(), set(), []
    for r in records:
        k = nkey(r["text"])
        if r["id"] in seen_ids or k in seen_txt:
            continue
        seen_ids.add(r["id"])
        seen_txt.add(k)
        dedup.append(r)
    records = dedup
    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8, learning_rate=1e-3,
        eval_every=max(200, args.steps // 10), profile="foundation", stages=("letters",),
        lesson_id=lesson_id,
        training_ids=tuple(r["id"] for r in records if r["id"] in {x["id"] for x in tr}),
        development_ids=tuple(r["id"] for r in records if r["id"] in {x["id"] for x in dv}),
        answer_masked=True,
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

    result = {"stage": args.stage, "grade": args.grade, "lesson_id": lesson_id,
              "checkpoint": report["checkpoint"], "weights_sha256": state["weights_sha256"],
              "train_count": len(tr), "dev_count": len(dv),
              "unseen": unseen, "threshold": args.threshold, "exam_passed": passed,
              "ledger_status": dec["status"], "ledger_reasons": dec.get("reasons", []),
              "parent": parent["lesson_id"]}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"grade": args.grade, "train": len(tr), "dev": len(dv),
                      "unseen": unseen["exact_accuracy"], "passed": passed,
                      "ledger": dec["status"]}, indent=2))


if __name__ == "__main__":
    main()
