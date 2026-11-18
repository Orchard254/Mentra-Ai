"""Byte-tokenizer K0 ladder — architecture/input change, same model size.

Root cause fixed: the BPE merged characters (scp->['sc','p']), so first/last-
character was not representable. A zero-merge byte BPE (vocab 260) makes every
character a token. Same 4-layer/256-dim model (NOT larger). Train K0 first/last
from fresh weights with the byte tokenizer, gated on unseen tokens.

Usage:
  python scripts/byte_k0_ladder.py --grade all --steps 3000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from kicd_stage_qualified import exam

TOK = ByteBPE.load("runs/byte-v1/tokenizer.json")
OUT = Path("output/byte-k0")
LEDGER = OUT / "ledger"
DATA = Path("output/sanitize/converted")
GRADES = ["pp1", "pp2", "g1", "g2", "g3"]


def nkey(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def grade_of(r):
    m = re.match(r"kicd-(pp1|pp2|g\d+)-", r.get("source_record_id", ""))
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grade", default="all")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--threshold", type=float, default=0.95)
    args = ap.parse_args()

    from mentra.data.documents import load_documents
    rows = load_documents(DATA / "k0" / "train.jsonl") + load_documents(DATA / "k0" / "development.jsonl")
    first_last = [r for r in rows if "K0_FIRST" in r["family"] or "K0_LAST" in r["family"]]

    grades = GRADES if args.grade == "all" else [args.grade]
    for grade in grades:
        out = OUT / grade
        if (out / "result.json").exists():
            print(f"skip {grade}")
            continue
        out.mkdir(parents=True, exist_ok=True)
        cur = [r for r in first_last if grade_of(r) == grade]
        tr = [r for r in cur if r["split"] == "train"]
        dv = [r for r in cur if r["split"] == "development"]
        if len(tr) < 50 or len(dv) < 20:
            # widen: use all K0 first/last tokens (shared vocabulary) for small grades
            tr = [r for r in first_last if r["split"] == "train"]
            dv = [r for r in first_last if r["split"] == "development"]
        seen = set()
        tr = [r for r in tr if nkey(r["text"]) not in seen and not seen.add(nkey(r["text"]))]
        seen = set()
        dv = [r for r in dv if nkey(r["text"]) not in seen and not seen.add(nkey(r["text"]))]

        opts = LanguageOptions(
            total_steps=args.steps, sequence_length=64, batch_size=8, learning_rate=1e-3,
            eval_every=max(200, args.steps // 10), profile="foundation", stages=("letters",),
            lesson_id=f"V2/BYTE/K0/{grade.upper()}",
            training_ids=tuple(r["id"] for r in tr), development_ids=tuple(r["id"] for r in dv),
            answer_masked=True, allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0,
        )
        is_root = (grade == grades[0] and not LEDGER.exists())
        report = train(tr + dv, TOK, out, opts, _continuation=None if is_root else None)
        state = load(report["checkpoint"])
        un = exam(restore_model(state), tokenizer_from_state(state), dv)
        by = {}
        for rule in ("K0_FIRST", "K0_LAST"):
            sub = [r for r in dv if f":{rule}:" in r["family"]]
            if sub:
                by[rule] = exam(restore_model(state), tokenizer_from_state(state), sub)["exact_accuracy"]
        passed = un["exact_accuracy"] >= args.threshold and un["termination_rate"] >= 1.0
        result = {"grade": grade, "tokenizer": "byte-v1 (260, zero merges)",
                  "train": len(tr), "dev": len(dv), "unseen": un["exact_accuracy"],
                  "by_rule": by, "term": un["termination_rate"], "passed": passed,
                  "step": report["step"], "weights_sha256": state["weights_sha256"]}
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
