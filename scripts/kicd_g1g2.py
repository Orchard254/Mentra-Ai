"""G1 letter-matching + G2 short-paragraph lessons (deterministic, gated).

G1: real KICD letter-recognition/matching (the operation that generalized),
    reusing the reviewed K0_MATCH records with unseen dev pairs.
G2: 'write a short paragraph' = deterministic composition of known G1 sentence
    frames; answer computable from the prompt's pair list; shared vocabulary,
    disjoint dev combinations.

Both continue the accepted parent with 15% replay + retention; 95% unseen gate.
Outputs: output/g1-match, output/g2-paragraph
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
CONSENT = ("The project owner authorized original Mentra Academy educational content "
           "creation and KICD-aligned curriculum preparation on 2026-11-17.")

NOUNS = ("cat mat dog sun ball pen cup book fish bird tree car bus hat cow goat hen "
         "mango apple rain water bag door star kite egg pig").split()
PARA_TPL = [
    "Write a short paragraph about: {pairs}",
    "Make a paragraph using these pairs: {pairs}",
    "Write sentences about: {pairs}",
]


def nkey(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def build_g2():
    rows, seen = [], set()
    for n in (2, 3):  # 2-3 sentence paragraphs (KICD G2: 3-4 sentences)
        for a in NOUNS:
            others = [x for x in NOUNS if x != a]
            for bi, b in enumerate(others[:6]):
                extra = [(a, b)]
                for i in range(n - 1):
                    extra.append((others[(bi + i + 1) % len(others)],
                                  others[(bi + i + 4) % len(others)]))
                pairs = extra
                combos = tuple(sorted(set(pairs)))
                if len(set(pairs)) != n:
                    continue
                prompt_pairs = ", ".join(f"{x}/{y}" for x, y in pairs)
                answer = " ".join(f"The {x} is on the {y}." for x, y in pairs)
                text = f"{PARA_TPL[len(combos) % len(PARA_TPL)].format(pairs=prompt_pairs)}\nStudent: {answer}"
                k = nkey(text)
                if k in seen:
                    continue
                seen.add(k)
                bkt = int(hashlib.sha256(("g2para-v1:" + "|".join(prompt_pairs for _ in [0]) + str(combos)).encode()).hexdigest(), 16) % 10
                split = "development" if bkt < 2 else "train"
                rows.append({
                    "id": f"g2para-{split}-{len(rows):06d}", "text": text,
                    "license": "owner-authorized", "consent": CONSENT,
                    "provenance": "kicd_g2_paragraph_v1|" + "|".join(f"{x}-{y}" for x, y in pairs),
                    "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
                    "stage": "sentences", "split": split,
                    "family": f"g2para:{split}:v1", "template_family": f"g2para:tpl{len(combos)%3}:{split}:v1",
                    "version": "1.0.0", "storage_location": f"output/g2-paragraph/data/{split}.jsonl",
                    "approved": True,
                })
    return rows


def load_parent_records(pstate):
    needed = {i for i, h, s in pstate["sources"]["receipts"]}
    seen, rows = set(), []
    for base in [Path("output/academy/grades"), Path("output/academy/lessons"),
                 Path("output/kicd-lineage"), Path("output/sanitize/converted"),
                 Path("output/g1-sentence")]:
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
                if d.get("id") in needed and d["id"] not in seen:
                    seen.add(d["id"])
                    rows.append(d)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["g1-match", "g2-paragraph"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--threshold", type=float, default=0.95)
    args = ap.parse_args()

    lesson_id = {"g1-match": "V2/KICD/G1/letter-match", "g2-paragraph": "V2/KICD/G2/paragraph"}[args.stage]
    out = Path("output/g1-match" if args.stage == "g1-match" else "output/g2-paragraph")
    if (out / "result.json").exists():
        raise SystemExit(f"already done: {out}")
    out.mkdir(parents=True, exist_ok=True)

    tok = ByteBPE.load(TOKENIZER)
    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])

    if args.stage == "g1-match":
        all_rows = load_documents(DATA / "k0" / "train.jsonl") + load_documents(DATA / "k0" / "development.jsonl")
        rows = [r for r in all_rows if "K0_MATCH_FIRST" in r["family"] or "K0_MATCH_LAST" in r["family"]]
        max_new = 16
    else:
        rows = build_g2()
        max_new = 64

    tr = [r for r in rows if r["split"] == "train"]
    dv = [r for r in rows if r["split"] == "development"]
    parent_rows = load_parent_records(pstate)
    pkeys = {nkey(r["text"]) for r in parent_rows}
    tr = [r for r in tr if nkey(r["text"]) not in pkeys]
    dv = [r for r in dv if nkey(r["text"]) not in pkeys]
    seen = set()
    recs = []
    for r in parent_rows + tr + dv:
        if nkey(r["text"]) not in seen:
            seen.add(nkey(r["text"]))
            recs.append(r)
    if not tr or not dv:
        raise SystemExit("insufficient data")

    old_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "train"}))
    ret_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))
    origin = {**pstate, "replay_ids": old_ids, "retention_ids": ret_ids,
              "parent": {"sha256": parent["checkpoint_sha256"], "weights_sha256": parent["weights_sha256"],
                         "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}

    plan = {"schema": "mentra-academy-qualification-plan-v1", "lesson_id": lesson_id,
            "stage": args.stage, "threshold": args.threshold, "steps": args.steps,
            "train": len(tr), "dev": len(dv), "max_new_tokens": max_new}
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8, learning_rate=1e-3,
        eval_every=max(200, args.steps // 10), profile="foundation", stages=("letters", "sentences"),
        lesson_id=lesson_id, training_ids=tuple(r["id"] for r in tr),
        development_ids=tuple(r["id"] for r in dv), answer_masked=True,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0,
    )
    report = train(recs, tok, out, opts, _continuation=origin)
    state = load(report["checkpoint"])
    un = exam(restore_model(state), tokenizer_from_state(state), dv, max_new_tokens=max_new)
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
    res = {"lesson": lesson_id, "train": len(tr), "dev": len(dv),
           "unseen": un["exact_accuracy"], "term": un["termination_rate"],
           "passed": passed, "ledger": dec["status"], "reasons": dec.get("reasons", []),
           "step": report["step"], "weights": state["weights_sha256"]}
    (out / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
