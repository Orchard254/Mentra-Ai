"""Consolidation lesson: restore every taught writing format on one student.

The accepted G4 checkpoint passes its own unseen exam but was measured at 0% on
the G1 sentence, G2 paragraph and G3 composition unseen exams: the last lesson
overwrote earlier ones, and the old retention check (dev loss) hid it.

This lesson continues the accepted checkpoint on a BALANCED mix of the three
earlier formats (85% of presentations) with the newest G4 format as declared
replay (15%). It is accepted only if ALL FOUR unseen exams pass at 95% with
full termination. A failed candidate never replaces the accepted student.

Optimizer handling: the trainer always creates a fresh AdamW on continuation
(`optimizer_reset_at_lesson=True`). We declare a lower learning rate for this
consolidation segment so the balanced mix is not overridden by one format.

Usage: python scripts/consolidate_lessons.py --steps 3000
Output: output/consolidation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.curriculum.planner import RetentionPolicy, accepted, ledger_lock, record_decision
from mentra.data.documents import windows
from mentra.evaluation.language import next_token_metrics
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from kicd_stage_qualified import exam

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
OUT = Path("output/consolidation")

# Owner-authorized 2026-11-19, bounded to consolidation lessons only.
# A consolidation deliberately reallocates capacity across several previously
# taught formats. The default +0.25 tolerance was calibrated for a single small
# new-skill lesson; measured all-format candidates land near +0.50 on the mixed
# 1,996-row dev corpus. Normal new lessons KEEP the default +0.25 policy.
# All other checks (unseen exams, termination, native update, train/dev loss,
# exact parent lineage) stay unchanged.
CONSOLIDATION_MAX_LOSS_INCREASE = 0.60

# Saved, disjoint development splits — these are the unseen exams.
EXAMS = {
    "G1 sentence": Path("output/g1-sentence/data/development.jsonl"),
    "G2 paragraph": Path("output/g2-paragraph-data/development.jsonl"),
    "G3 composition": Path("output/g3-composition/data/development.jsonl"),
    "G4 SMS": Path("output/g4-purposeful/data/development.jsonl"),
}
# TRAIN sources for the three earlier formats; G4 TRAIN is held as replay.
TRAIN_SETS = {
    "G1 sentence": Path("output/g1-sentence/data/train.jsonl"),
    "G2 paragraph": Path("output/g2-paragraph-data/train.jsonl"),
    "G3 composition": Path("output/g3-composition/data/train.jsonl"),
}
REPLAY_SET = Path("output/g4-purposeful/data/train.jsonl")
# The earliest taught skill is letter/word matching. Omitting it from a
# consolidation mix erases it even when every later writing exam improves.
EARLY_TRAIN_SETS = (
    Path("output/kicd-lineage/data/k0_train.jsonl"),
    Path("output/kicd-lineage/data/k1_train.jsonl"),
    Path("output/kicd-lineage/data/k2_train.jsonl"),
    Path("output/sanitize/converted/k0/train.jsonl"),
    Path("output/sanitize/converted/k1/train.jsonl"),
    Path("output/sanitize/converted/k2/train.jsonl"),
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_prior_records(pstate: dict) -> list[dict]:
    """Load the parent's declared retention sources from the existing data tree."""
    needed = {i for i, h, s in pstate["sources"]["receipts"] if s == "development"}
    seen, rows = set(), []
    for base in (Path("output/g4-purposeful"), Path("output/g3-composition"), Path("output/g2-paragraph-data"),
                 Path("output/g2-paragraph"), Path("output/g1-match"), Path("output/g1-sentence"),
                 Path("output/academy/grades"), Path("output/academy/lessons"),
                 Path("output/kicd-lineage"), Path("output/sanitize/converted")):
        if not base.exists():
            continue
        for path in base.rglob("*.jsonl"):
            for row in read_jsonl(path):
                ident = row.get("id")
                if ident in needed and ident not in seen:
                    seen.add(ident)
                    rows.append(row)
    if not rows:
        raise SystemExit("no prior retention sources resolvable")
    return rows


def promote(candidate: str, out: Path, args) -> None:
    """Re-gate an existing all-exams-passing candidate under the bounded policy.

    Used after the owner authorized a wider retention tolerance for
    consolidation lessons specifically. Weights are never modified; every
    measurement is recomputed from the candidate bytes.
    """
    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])
    state = load(candidate)
    if state.get("parent", {}).get("sha256") != parent["checkpoint_sha256"]:
        raise SystemExit("candidate is not a child of the accepted parent")
    if state["initial_weights_sha256"] != parent["weights_sha256"]:
        raise SystemExit("candidate did not inherit exact accepted weights")

    exams = {name: read_jsonl(path) for name, path in EXAMS.items()}
    model = restore_model(state)
    tokenizer = tokenizer_from_state(state)
    scores = {name: exam(model, tokenizer, rows, max_new_tokens=80) for name, rows in exams.items()}
    passed = all(s["exact_accuracy"] >= args.threshold and s["termination_rate"] >= 1.0
                 for s in scores.values())

    plan = {
        "schema": "mentra-consolidation-promotion-v1",
        "lesson_id": state["lesson_id"], "candidate": candidate,
        "candidate_sha256": state["weights_sha256"],
        "owner_decision": "bounded retention tolerance authorized 2026-11-19 for consolidation lessons only",
        "policy": {"max_loss_increase": CONSOLIDATION_MAX_LOSS_INCREASE,
                   "scope": "consolidation lessons only; normal new lessons keep 0.25"},
        "exams": {name: {"rows": len(rows), "threshold": args.threshold,
                         "require_termination": 1.0} for name, rows in exams.items()},
    }
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(
        json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    prior_rows = load_prior_records(pstate)
    prior_win = windows(prior_rows, ByteBPE.load(TOKENIZER), 64, split="development")
    before = {"letters": next_token_metrics(restore_model(pstate), prior_win)}
    after = {"letters": next_token_metrics(restore_model(state), prior_win)}

    qualification = {
        "schema": "mentra-academy-qualification-v1", "passed": passed,
        "reasons": [] if passed else ["all_lesson_exams_not_passed"],
        "plan_sha256": plan_sha,
        "unseen_exams": {name: {"exact_accuracy": scores[name]["exact_accuracy"],
                                "termination_rate": scores[name]["termination_rate"]}
                         for name in exams},
    }
    policy = RetentionPolicy(max_loss_increase=CONSOLIDATION_MAX_LOSS_INCREASE)
    with ledger_lock(LEDGER) as directory:
        decision = record_decision(directory, candidate, state, before=before, after=after,
                                   policy=policy, parent=parent, qualification=qualification)
    result = {"lesson": state["lesson_id"], "passed": passed, "ledger": decision["status"],
              "ledger_reasons": decision.get("reasons", []),
              "exams": {name: {"n": scores[name]["n"], "accuracy": scores[name]["exact_accuracy"],
                               "termination": scores[name]["termination_rate"]} for name in exams},
              "letter_loss_before": before["letters"]["loss"],
              "letter_loss_after": after["letters"]["loss"],
              "weights": state["weights_sha256"], "checkpoint": candidate}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--learning-rate", type=float, default=5e-4)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--letter-rows", type=int, default=400,
                    help="stratified K0/K1/K2 TRAIN rows kept in the consolidation mix")
    ap.add_argument("--cap-per-format", type=int, default=None,
                    help="cap rows taken from each easy writing format")
    ap.add_argument("--out", default=None, help="smoke-test output directory")
    ap.add_argument("--no-ledger", action="store_true", help="do not record a decision")
    ap.add_argument("--promote", default=None, help="re-gate an existing candidate under the bounded policy")
    args = ap.parse_args()

    out = Path(args.out) if args.out else OUT
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)
    if args.promote:
        promote(args.promote, out, args)
        return

    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])

    exams = {name: read_jsonl(path) for name, path in EXAMS.items()}
    train_rows = []
    for name, path in TRAIN_SETS.items():
        rows = read_jsonl(path)
        if args.cap_per_format and name != "G3 composition":
            rng_cap = random.Random(42 + len(name))
            rng_cap.shuffle(rows)
            rows = rows[: args.cap_per_format]
        train_rows.extend(rows)
    # Deterministic, roughly equal sample from each early grade so the
    # oldest skill is rehearsed alongside the writing formats.
    rng = random.Random(42)
    early = []
    for path in EARLY_TRAIN_SETS:
        rows = read_jsonl(path)
        rng.shuffle(rows)
        early.extend(rows[: args.letter_rows // len(EARLY_TRAIN_SETS)])
    train_rows.extend(early)
    replay_rows = read_jsonl(REPLAY_SET)
    # The trainer's development split is the earlier exams: their loss is high
    # now and must fall, which is exactly what `verdict` checks.
    monitor_rows = [row for name, rows in exams.items() if name != "G4 SMS" for row in rows]
    prior_rows = load_prior_records(pstate)

    if not train_rows or not replay_rows or not monitor_rows:
        raise SystemExit("insufficient consolidation data")

    # Pre-register the gate BEFORE scoring any candidate.
    plan = {
        "schema": "mentra-consolidation-plan-v1",
        "lesson_id": "V2/KICD/consolidation/all-lessons",
        "parent_lesson": parent["lesson_id"],
        "exams": {name: {"rows": len(rows), "threshold": args.threshold,
                         "require_termination": 1.0} for name, rows in exams.items()},
        "mix": {"train_formats": list(TRAIN_SETS), "early_letter_rows": len(early),
                "early_sources": [str(p) for p in EARLY_TRAIN_SETS],
                "replay_format": "G4 SMS", "replay_percent": 15},
        "optimizer": {"kind": "fresh AdamW on continuation", "learning_rate": args.learning_rate,
                      "steps": args.steps},
        "source_counts": {"train": len(train_rows), "replay": len(replay_rows),
                          "monitor": len(monitor_rows), "retention": len(prior_rows)},
    }
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(
        json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    # Deduplicate by id AND normalized text: the sanitized early grades reuse
    # some exercises across K0/K1/K2, and `validate_documents` rejects both.
    records, seen_ids, seen_text = [], set(), set()
    accepted_ids: set[str] = set()
    for row in prior_rows + replay_rows + monitor_rows + train_rows:
        text_key = " ".join(row["text"].casefold().split())
        if row["id"] in seen_ids or text_key in seen_text:
            continue
        seen_ids.add(row["id"])
        seen_text.add(text_key)
        accepted_ids.add(row["id"])
        records.append(row)
    training_ids = tuple(row["id"] for row in train_rows if row["id"] in accepted_ids)
    replay_ids = tuple(row["id"] for row in replay_rows if row["id"] in accepted_ids)
    if set(training_ids) & set(replay_ids):
        raise SystemExit("train and replay sources overlap")
    retention_ids = tuple(i for i in sorted({i for i, h, s in pstate["sources"]["receipts"]
                                             if s == "development"}) if i in accepted_ids)

    origin = {**pstate, "replay_ids": replay_ids, "retention_ids": retention_ids,
              "parent": {"sha256": parent["checkpoint_sha256"],
                         "weights_sha256": parent["weights_sha256"],
                         "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}

    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8,
        learning_rate=args.learning_rate, eval_every=max(250, args.steps // 10),
        profile="foundation", stages=("letters", "sentences"),
        lesson_id=plan["lesson_id"], training_ids=training_ids,
        development_ids=tuple(row["id"] for row in monitor_rows),
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=3600.0,
    )

    tok = ByteBPE.load(TOKENIZER)
    report = train(records, tok, out, opts, _continuation=origin)
    state = load(report["checkpoint"])
    model = restore_model(state)
    tokenizer = tokenizer_from_state(state)

    scores = {}
    for name, rows in exams.items():
        scores[name] = exam(model, tokenizer, rows, max_new_tokens=80)
    passed = all(s["exact_accuracy"] >= args.threshold and s["termination_rate"] >= 1.0
                 for s in scores.values())
    reasons = [] if passed else ["all_lesson_exams_not_passed"]

    prior_win = windows(prior_rows, tok, 64, split="development")
    before = {"letters": next_token_metrics(restore_model(pstate), prior_win)}
    after = {"letters": next_token_metrics(restore_model(state), prior_win)}

    qualification = {
        "schema": "mentra-academy-qualification-v1", "passed": passed, "reasons": reasons,
        "plan_sha256": plan_sha,
        "unseen_exams": {name: {"exact_accuracy": scores[name]["exact_accuracy"],
                                "termination_rate": scores[name]["termination_rate"]}
                         for name in exams},
    }
    decision = {"status": "smoke-test", "reasons": []}
    if not args.no_ledger:
        with ledger_lock(LEDGER) as directory:
            decision = record_decision(directory, report["checkpoint"], state, before=before,
                                       after=after, policy=RetentionPolicy(), parent=parent,
                                       qualification=qualification)

    result = {"lesson": plan["lesson_id"], "passed": passed, "ledger": decision["status"],
              "ledger_reasons": decision.get("reasons", []),
              "exams": {name: {"n": scores[name]["n"],
                               "accuracy": scores[name]["exact_accuracy"],
                               "termination": scores[name]["termination_rate"]}
                        for name in exams},
              "weights": state["weights_sha256"],
              "checkpoint": str(report["checkpoint"]), "step": report["step"]}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
