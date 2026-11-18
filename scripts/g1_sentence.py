"""G1 sentence composition — KICD G1 'make a sentence with X and Y'.

Deterministic frame: given two KICD-grounded words, produce a fixed 4-word
sentence 'the W1 is on the W2' style. Answer computable from prompt; train/dev
share vocabulary with disjoint word pairs. Continues the accepted parent with
replay + retention; gated at 95% unseen.

Output: output/g1-sentence/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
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
OUT = Path("output/g1-sentence")
CONSENT = ("The project owner authorized original Mentra Academy educational content "
           "creation and KICD-aligned curriculum preparation on 2026-11-17.")

NOUNS = ("cat mat dog sun ball pen cup book fish bird tree car bus hat cow goat hen "
         "mango apple rain water bag door star kite").split()
FRAMES = [
    ("Make a sentence with {a} and {b}.", "The {a} is on the {b}."),
    ("Write a sentence using {a} and {b}.", "The {a} is on the {b}."),
    ("Use {a} and {b} in a sentence.", "The {a} is on the {b}."),
]


def nkey(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def build():
    pairs = [(a, b) for a in NOUNS for b in NOUNS if a != b]
    rows, seen = [], set()
    for i, (a, b) in enumerate(pairs):
        q, ans = FRAMES[i % len(FRAMES)]
        text = f"{q.format(a=a, b=b)}\nStudent: {ans.format(a=a, b=b)}"
        k = nkey(text)
        if k in seen:
            continue
        seen.add(k)
        bucket = int(hashlib.sha256(("g1sent-v1:" + a + b).encode()).hexdigest(), 16) % 10
        split = "development" if bucket < 2 else "train"
        rows.append({
            "id": f"g1sent-{split}-{i:06d}", "text": text,
            "license": "owner-authorized", "consent": CONSENT,
            "provenance": f"kicd_g1_sentence_frame_v1|a={a}|b={b}",
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
            "stage": "sentences", "split": split,
            "family": f"g1sent:{split}:v1", "template_family": f"g1sent:tpl{i%3}:{split}:v1",
            "version": "1.0.0", "storage_location": str(OUT / "data" / f"{split}.jsonl"),
            "approved": True,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--threshold", type=float, default=0.95)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    tok = ByteBPE.load(TOKENIZER)
    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])
    rows = build()
    tr = [r for r in rows if r["split"] == "train"]
    dv = [r for r in rows if r["split"] == "development"]

    # parent receipt records
    needed = {i for i, h, s in pstate["sources"]["receipts"]}
    seen_ids = set()
    parent_rows = []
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

    plan = {"schema": "mentra-academy-qualification-plan-v1", "lesson_id": "V2/KICD/G1/sentence",
            "objective": "KICD G1 make-a-sentence frame", "threshold": args.threshold,
            "steps": args.steps, "train": len(tr), "dev": len(dv)}
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (OUT / "plan.json").write_text(json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8, learning_rate=1e-3,
        eval_every=max(200, args.steps // 10), profile="foundation", stages=("letters", "sentences"),
        lesson_id="V2/KICD/G1/sentence",
        training_ids=tuple(r["id"] for r in tr), development_ids=tuple(r["id"] for r in dv),
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0,
    )
    report = train(recs, tok, OUT, opts, _continuation=origin)
    state = load(report["checkpoint"])
    un = exam(restore_model(state), tokenizer_from_state(state), dv)
    passed = un["exact_accuracy"] >= args.threshold and un["termination_rate"] >= 1.0
    qual = {"schema": "mentra-academy-qualification-v1", "passed": passed,
            "reasons": [] if passed else ["unseen_below_threshold"], "plan_sha256": plan_sha}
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
    res = {"lesson": "V2/KICD/G1/sentence", "train": len(tr), "dev": len(dv),
           "unseen": un["exact_accuracy"], "term": un["termination_rate"],
           "passed": passed, "ledger": dec["status"], "step": report["step"],
           "weights": state["weights_sha256"]}
    (OUT / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
