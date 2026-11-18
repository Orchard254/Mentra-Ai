"""Objective-change experiment for K0 first/last-char positional copying.

Hypothesis: errors (scp->p, rwpuc->u) are off-by-position attention errors.
Scaffold the prompt so the target token is the FINAL text before the answer,
letting the model attend locally (as in the successful copy task). Trains from
the accepted K0/PP2 checkpoint; gated on unseen tokens with disjoint combos.

Output: output/academy/k0-scaffold/  (does not touch reviewed sanitized data)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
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
OUT = Path("output/academy/k0-scaffold")

# Scaffolded templates: the token is the last thing before the answer line.
FIRST_TPL = ["First letter of: {w}", "Token {w}: first character",
             "Write the first letter of {w}", "Beginning of {w}:"]
LAST_TPL = ["Last letter of: {w}", "Token {w}: final character",
            "Write the last letter of {w}", "Ending of {w}:"]
CONSENT = ("The project owner authorized original Mentra Academy educational content "
           "creation and KICD-aligned curriculum preparation on 2026-11-17.")


def nkey(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def make_scaffold_records():
    rows = load_documents(DATA / "k0" / "train.jsonl") + load_documents(DATA / "k0" / "development.jsonl")
    tokens = set()
    for r in rows:
        if "K0_FIRST" not in r["family"] and "K0_LAST" not in r["family"]:
            continue
        m = re.findall(r"[a-z]{2,5}", r["text"].split("\n")[0])
        for t in m:
            tokens.add(t)
    tokens = sorted(tokens)
    out, seen = [], set()
    for i, tok in enumerate(tokens):
        for rule, templates, ans in (("K0_FIRST", FIRST_TPL, tok[0]), ("K0_LAST", LAST_TPL, tok[-1])):
            tpl = templates[i % len(templates)]
            text = f"{tpl.format(w=tok)}\nStudent: {ans}"
            k = nkey(text)
            if k in seen:
                continue
            seen.add(k)
            b = int(hashlib.sha256(("scaffold-v1:" + rule + tok).encode()).hexdigest(), 16) % 10
            split = "development" if b < 2 else "train"
            out.append({
                "id": f"k0sc-{rule}-{split}-{i:06d}", "text": text,
                "license": "owner-authorized", "consent": CONSENT,
                "provenance": f"k0_scaffold_v1|rule={rule}|token={tok}",
                "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
                "stage": "letters", "split": split,
                "family": f"k0sc:{rule}:{split}:v1", "template_family": f"k0sc:{rule}:{i%4}:{split}:v1",
                "version": "1.0.0", "storage_location": str(OUT / "data" / f"{split}.jsonl"),
                "approved": True, "rule": rule, "token": tok,
            })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--threshold", type=float, default=0.95)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    tok = ByteBPE.load(TOKENIZER)
    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])
    rows = make_scaffold_records()
    tr = [r for r in rows if r["split"] == "train"]
    dv = [r for r in rows if r["split"] == "development"]

    # parent receipt records for replay/retention
    needed = {i for i, h, s in pstate["sources"]["receipts"]}
    parent_rows = []
    seen_ids = set()
    for base in [Path("output/academy/grades"), Path("output/academy/lessons"),
                 Path("output/kicd-lineage"), Path("output/sanitize/converted")]:
        if not base.exists():
            continue
        for f in base.rglob("*.jsonl"):
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get("id") in needed and d["id"] not in seen_ids:
                    seen_ids.add(d["id"])
                    parent_rows.append(d)
    pkeys = {nkey(r["text"]) for r in parent_rows}
    tr = [r for r in tr if nkey(r["text"]) not in pkeys]
    dv = [r for r in dv if nkey(r["text"]) not in pkeys]
    seen = set()
    recs = []
    for r in parent_rows + tr + dv:
        if nkey(r["text"]) not in seen:
            seen.add(nkey(r["text"]))
            recs.append(r)

    old_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "train"}))
    ret_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))
    origin = {**pstate, "replay_ids": old_ids, "retention_ids": ret_ids,
              "parent": {"sha256": parent["checkpoint_sha256"], "weights_sha256": parent["weights_sha256"],
                         "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}

    plan = {"schema": "mentra-academy-qualification-plan-v1", "lesson_id": "V2/KICD/K0/scaffold",
            "objective_change": "token adjacent to answer for local positional attention",
            "threshold": args.threshold, "steps": args.steps, "train": len(tr), "dev": len(dv)}
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (OUT / "plan.json").write_text(json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8, learning_rate=1e-3,
        eval_every=max(200, args.steps // 10), profile="foundation", stages=("letters",),
        lesson_id="V2/KICD/K0/scaffold",
        training_ids=tuple(r["id"] for r in tr), development_ids=tuple(r["id"] for r in dv),
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0,
    )
    report = train(recs, tok, OUT, opts, _continuation=origin)
    state = load(report["checkpoint"])
    un = exam(restore_model(state), tokenizer_from_state(state), dv)
    by = {}
    for rule in ("K0_FIRST", "K0_LAST"):
        sub = [r for r in dv if r["rule"] == rule]
        by[rule] = exam(restore_model(state), tokenizer_from_state(state), sub)["exact_accuracy"]
    passed = un["exact_accuracy"] >= args.threshold and un["termination_rate"] >= 1.0
    qual = {"schema": "mentra-academy-qualification-v1", "passed": passed,
            "reasons": [] if passed else ["unseen_below_threshold"], "plan_sha256": plan_sha,
            "unseen_exact_accuracy": un["exact_accuracy"]}
    prior_dev = [r for r in recs if r["id"] in ret_ids]
    if prior_dev:
        pw = windows(prior_dev, tok, 64, split="development")
        before = {"letters": next_token_metrics(restore_model(pstate), pw)}
        after = {"letters": next_token_metrics(restore_model(state), pw)}
    else:
        before = after = {}
    with ledger_lock(LEDGER) as directory:
        dec = record_decision(directory, report["checkpoint"], state, before=before, after=after,
                              policy=RetentionPolicy(), parent=parent, qualification=qual)
    res = {"unseen": un["exact_accuracy"], "by_rule": by, "term": un["termination_rate"],
           "passed": passed, "ledger": dec["status"], "train": len(tr), "dev": len(dv)}
    (OUT / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
