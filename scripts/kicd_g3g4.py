"""G3 guided composition + G4 purposeful text lessons (deterministic frames).

G3: KICD 'guided composition of ~5 sentences' — deterministic arrangement of a
    topic + given words into a fixed multi-sentence composition.
G4: KICD 'functional/purposeful writing (SMS, short letter)' — deterministic
    message frame with a recipient + topic.

Answers fully computable from the prompt; shared vocabulary; train/dev disjoint
word combinations. Continue accepted parent with 15% replay + retention; 95%
unseen exact-match gate. Saves lesson data so the lineage stays resolvable.
Outputs: output/g3-composition, output/g4-purposeful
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
CONSENT = ("The project owner authorized original Mentra Academy educational content "
           "creation and KICD-aligned curriculum preparation on 2026-11-17.")

WORDS = ("cat mat dog sun ball pen cup book fish bird tree car bus hat cow goat hen "
         "mango apple rain water bag door star kite egg pig house farm gate road").split()
PEOPLE = ("mother father sister brother teacher friend juma ado wanjiku otieno").split()


def nkey(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def build_g3():
    rows, seen = [], set()
    for topic in WORDS:
        others = [w for w in WORDS if w != topic]
        for k in range(6):
            ws = [others[(k + j) % len(others)] for j in range(4)]
            if len(set(ws)) != 4:
                continue
            prompt = f"Write a composition about {topic} using: {', '.join(ws)}."
            answer = (f"The {topic} is a {ws[0]}. The {ws[1]} is on the {ws[2]}. "
                      f"I like the {ws[3]}. The {topic} is good.")
            text = f"{prompt}\nStudent: {answer}"
            key = nkey(text)
            if key in seen:
                continue
            seen.add(key)
            bkt = int(hashlib.sha256(("g3comp-v1:" + topic + "|".join(ws)).encode()).hexdigest(), 16) % 10
            split = "development" if bkt < 2 else "train"
            rows.append({"id": f"g3comp-{split}-{len(rows):06d}", "text": text,
                         "license": "owner-authorized", "consent": CONSENT,
                         "provenance": "kicd_g3_composition_v1|topic=" + topic + "|" + ",".join(ws),
                         "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
                         "stage": "sentences", "split": split,
                         "family": f"g3comp:{split}:v1", "template_family": f"g3comp:tpl0:{split}:v1",
                         "version": "1.0.0", "storage_location": f"output/g3-composition/data/{split}.jsonl",
                         "approved": True})
    return rows


def build_g4():
    rows, seen = [], set()
    for person in PEOPLE:
        for topic in WORDS:
            prompt = f"Write a short SMS to {person} about {topic}."
            answer = f"Hello {person}, the {topic} is good. Thank you."
            text = f"{prompt}\nStudent: {answer}"
            key = nkey(text)
            if key in seen:
                continue
            seen.add(key)
            bkt = int(hashlib.sha256(("g4sms-v1:" + person + topic).encode()).hexdigest(), 16) % 10
            split = "development" if bkt < 2 else "train"
            rows.append({"id": f"g4sms-{split}-{len(rows):06d}", "text": text,
                         "license": "owner-authorized", "consent": CONSENT,
                         "provenance": "kicd_g4_sms_v1|to=" + person + "|topic=" + topic,
                         "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
                         "stage": "sentences", "split": split,
                         "family": f"g4sms:{split}:v1", "template_family": f"g4sms:tpl0:{split}:v1",
                         "version": "1.0.0", "storage_location": f"output/g4-purposeful/data/{split}.jsonl",
                         "approved": True})
    return rows


def load_parent_records(pstate):
    needed = {i for i, h, s in pstate["sources"]["receipts"]}
    seen, rows = set(), []
    for base in [Path("output/g3-composition"), Path("output/g2-paragraph-data"),
                 Path("output/g2-paragraph"), Path("output/g1-match"), Path("output/g1-sentence"),
                 Path("output/academy/grades"), Path("output/academy/lessons"),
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
                if d.get("id") in needed and d["id"] not in seen:
                    seen.add(d["id"])
                    rows.append(d)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["g3", "g4"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--threshold", type=float, default=0.95)
    args = ap.parse_args()

    lesson_id = "V2/KICD/G3/composition" if args.stage == "g3" else "V2/KICD/G4/purposeful"
    out = Path("output/g3-composition" if args.stage == "g3" else "output/g4-purposeful")
    if (out / "result.json").exists():
        raise SystemExit(f"already done: {out}")
    out.mkdir(parents=True, exist_ok=True)

    rows = build_g3() if args.stage == "g3" else build_g4()
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "development"):
        sub = [r for r in rows if r["split"] == split]
        (data_dir / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in sub) + "\n", encoding="utf-8")

    tok = ByteBPE.load(TOKENIZER)
    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])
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
            "train": len(tr), "dev": len(dv), "max_new_tokens": 80}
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
    un = exam(restore_model(state), tokenizer_from_state(state), dv, max_new_tokens=80)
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
