"""Single unified KICD-aligned lineage: K0 letters -> K1 blending -> K2 meaning.

Lessons are grounded in actual KICD PP1/PP2 vocabulary and themes (extracted from
datasets/curricula/english/kicd_*), with deterministic local labels, small shared
vocabularies and disjoint train/dev combinations. Each lesson is gated on an
unseen exact-match exam (preregistered threshold) and prior retention via the
official ledger's Academy qualification mechanism.

One ledger: output/kicd-lineage/ledger/. One continuing student.

Usage:
    python scripts/kicd_lineage.py --stage k0 --root
    python scripts/kicd_lineage.py --stage k1
    python scripts/kicd_lineage.py --stage k2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.curriculum.planner import (
    RetentionPolicy, accepted, ledger_lock, record_decision, register_root,
)
from mentra.data.documents import windows
from mentra.evaluation.language import next_token_metrics
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from kicd_stage_qualified import exam

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
ROOT = Path("output/kicd-lineage")
LEDGER = ROOT / "ledger"
DATA = ROOT / "data"

# Vocabulary extracted from the final KICD PP1/PP2 datasets.
KICD_WORDS = (
    "mother father sister brother family school teacher book pen cow goat hen bird "
    "mango apple red blue water rain sun cat dog goat lion bee ant hen crop farm "
    "bag cup door chair table ball drum star fish house gate road shop market "
    "green yellow black white morning afternoon goodbye thank please class child"
).split()
SYLLABLES = ["".join([c, v]) for c in "mbtdnprsk" for v in "aeiou"]
THEMES = ["Animals", "My Family", "My School", "My Home", "Water", "Weather",
          "Transport", "My Neighbourhood", "Myself", "Greetings"]
CONSONANTS = "mbtdnprskg"


def doc(rid, text, split, family):
    return {"id": rid, "text": text, "license": "owner-authorized",
            "provenance": "KICD-grounded deterministic lesson; no copied KICD text",
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
            "stage": "letters", "split": split, "family": family, "template_family": family,
            "version": "1.0.0", "storage_location": "generated", "approved": True,
            "consent": "owner-authorized KICD-aligned lesson generation 2026-11-17"}


def build_stage(stage: str, n: int, hold: int, seed: int):
    import random
    rng = random.Random(seed)
    if stage == "k0":
        # K0 letters: first letter of a KICD-letter-based token. Tokens are
        # random strings from the letters appearing in KICD PP1/PP2 vocabulary,
        # so train/dev share the letter inventory but not the token combinations.
        templates = [
            "What is the first letter of {w}?\nStudent: {a}",
            "The word {w} begins with which letter?\nStudent: {a}",
            "Look at {w}. Give its first letter.\nStudent: {a}",
            "Which letter starts the word {w}?\nStudent: {a}",
        ]
        letters = sorted({c for w in KICD_WORDS for c in w})
        all_tokens = []
        for _ in range(n + hold + 500):
            tok = "".join(rng.choice(letters) for _ in range(rng.randint(2, 6)))
            all_tokens.append((tok, tok[0]))
    elif stage == "k1":
        # K1 blending: combine two known syllables. All combinations enumerated
        # and split disjointly between train and dev.
        templates = [
            "Join {a} and {b}.\nStudent: {r}",
            "Blend {a} with {b}.\nStudent: {r}",
            "What word do {a} and {b} make?\nStudent: {r}",
            "Combine {a} + {b}.\nStudent: {r}",
        ]
        all_tokens = [(a, b) for a in SYLLABLES for b in SYLLABLES]
        rng.shuffle(all_tokens)
    elif stage == "k2":
        # K2 meaning: in-context word->theme-group lookup. Pairings defined per
        # row and varied; train/dev share the word+theme vocabulary, disjoint pairs.
        templates = [
            "Word: {w}. Group: {c}. Which group is {w}?\nStudent: {c}",
            "In this lesson, {w} is a {c}. Name the group for {w}.\nStudent: {c}",
            "The word {w} belongs to {c}. What group is {w}?\nStudent: {c}",
        ]
        all_tokens = [(w, c) for w in KICD_WORDS for c in THEMES]
        rng.shuffle(all_tokens)
        # K2 needs more training rows than the 540 raw pairs. Vary the template
        # index as a third factor to expand unique examples (same rule, more
        # phrasings), then split disjointly. Templates are applied in rows().
        k2_templates = 3
        all_tokens = [(w, c, k) for (w, c) in all_tokens for k in range(k2_templates)]
        rng.shuffle(all_tokens)
    else:
        raise SystemExit(f"unknown stage {stage}")

    seen = set()
    uniq = []
    for it in all_tokens:
        key = tuple(it)
        if key not in seen:
            seen.add(key)
            uniq.append(it)
    rng.shuffle(uniq)
    n_train = min(n, len(uniq) - hold)
    if n_train < 1 or len(uniq) - n_train < hold:
        raise SystemExit(f"{stage}: not enough unique combos ({len(uniq)}) for n={n} hold={hold}")
    tr_items, dv_items = uniq[:n_train], uniq[n_train:n_train + hold]

    def rows(its, split, prefix):
        out, seen_text = [], set()
        for i, it in enumerate(its):
            if stage == "k0":
                text = templates[i % len(templates)].format(w=it[0], a=it[1])
            elif stage == "k1":
                text = templates[i % len(templates)].format(a=it[0], b=it[1], r=it[0] + it[1])
            else:
                text = templates[it[2] % len(templates)].format(w=it[0], c=it[1])
            key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
            if key in seen_text:
                continue
            seen_text.add(key)
            out.append(doc(f"{prefix}-{split}-{i:06d}", text, split, f"kicd:{stage}:{split}:v1"))
        return out
    tr_rows = rows(tr_items, "train", stage.upper())
    dv_rows = rows(dv_items, "development", stage.upper())
    # guarantee no train/dev text overlap
    tr_norm = {" ".join(unicodedata.normalize("NFKC", r["text"]).casefold().split()) for r in tr_rows}
    dv_rows = [r for r in dv_rows
               if " ".join(unicodedata.normalize("NFKC", r["text"]).casefold().split()) not in tr_norm]
    return tr_rows, dv_rows


def load_prior(stage: str) -> list[dict]:
    rows = []
    for s in ["k0", "k1", "k2"]:
        if s == stage:
            continue
        for split in ("train", "development"):
            p = DATA / f"{s}_{split}.jsonl"
            if p.exists():
                rows += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["k0", "k1", "k2"])
    ap.add_argument("--root", action="store_true")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--hold", type=int, default=400)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--output", default=str(ROOT))
    args = ap.parse_args()

    out = Path(args.output) / args.stage
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)
    DATA.mkdir(parents=True, exist_ok=True)

    tok = ByteBPE.load(TOKENIZER)
    seed = 3000 + ["k0", "k1", "k2"].index(args.stage)
    tr, dv = build_stage(args.stage, args.n, args.hold, seed)
    if not tr or not dv:
        raise SystemExit("empty stage data")
    (DATA / f"{args.stage}_train.jsonl").write_text("\n".join(json.dumps(r) for r in tr) + "\n", encoding="utf-8")
    (DATA / f"{args.stage}_development.jsonl").write_text("\n".join(json.dumps(r) for r in dv) + "\n", encoding="utf-8")

    lesson_id = f"V2/KICD/{args.stage.upper()}/grounded"
    plan = {"schema": "mentra-academy-qualification-plan-v1", "lesson_id": lesson_id,
            "stage": args.stage, "threshold": args.threshold, "steps": args.steps,
            "profile": "foundation", "answer_masked": True,
            "grounded_in": "KICD PP1/PP2 themes and vocabulary (no copied KICD text)",
            "train_count": len(tr), "dev_count": len(dv),
            "label_source": "deterministic local rule; no teacher model"}
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    baseline = exam(LanguageModel(LanguageConfig.foundation()), tok, dv)
    prior = load_prior(args.stage)
    records = prior + tr + dv

    if args.root:
        old_ids, retention_ids, origin = (), (), None
    else:
        parent = accepted(LEDGER)
        pstate = load(parent["checkpoint"])
        old_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "train"}))
        retention_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))
        origin = {**pstate, "replay_ids": old_ids, "retention_ids": retention_ids,
                  "parent": {"sha256": parent["checkpoint_sha256"], "weights_sha256": parent["weights_sha256"],
                             "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}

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
    reasons = [] if passed else ["unseen_below_threshold"]
    qual = {"schema": "mentra-academy-qualification-v1", "passed": passed, "reasons": reasons,
            "plan_sha256": plan_sha, "unseen_exact_accuracy": unseen["exact_accuracy"],
            "unseen_termination_rate": unseen["termination_rate"]}

    prior_dev = [r for r in records if r["id"] in retention_ids]
    if prior_dev:
        pw = windows(prior_dev, tok, 64, split="development")
        before = {"letters": next_token_metrics(restore_model(origin), pw)}
        after = {"letters": next_token_metrics(restore_model(state), pw)}
    else:
        before = after = {}
    if args.root:
        if passed:
            decision = register_root(report["checkpoint"], LEDGER, RetentionPolicy(), qual)
        else:
            decision = {"status": "rejected", "reasons": reasons}
    else:
        with ledger_lock(LEDGER) as directory:
            decision = record_decision(directory, report["checkpoint"], state, before=before,
                                       after=after, policy=RetentionPolicy(), parent=accepted(LEDGER),
                                       qualification=qual)
    result = {"stage": args.stage, "lesson_id": lesson_id, "checkpoint": report["checkpoint"],
              "weights_sha256": state["weights_sha256"], "step": report["step"],
              "baseline": {k: v for k, v in baseline.items() if k != "samples"},
              "unseen": unseen, "threshold": args.threshold, "exam_passed": passed,
              "ledger_status": decision["status"], "ledger_reasons": decision.get("reasons", []),
              "grounded_in": "KICD PP1/PP2 themes & vocabulary"}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("stage", "step", "threshold", "exam_passed", "ledger_status")}, indent=2))
    print("unseen:", unseen["exact_accuracy"], "term:", unseen["termination_rate"])


if __name__ == "__main__":
    main()
