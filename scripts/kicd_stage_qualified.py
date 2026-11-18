"""Build structured K1/K2 lessons and gate ledger acceptance on an unseen exam.

Train and dev share the same template families (structurally related) but use
disjoint operands (genuinely unseen). Labels are deterministic local rules; no
teacher model. The unseen exact-match exam is written into an Academy
qualification record, so the official ledger rejects the stage unless the exam
passes in addition to retention.

Usage:
    python scripts/kicd_stage_qualified.py --stage k1
    python scripts/kicd_stage_qualified.py --stage k2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.curriculum.planner import RetentionPolicy, accepted, ledger_lock, record_decision
from mentra.inference.language import sample
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/foundation-official/ledger")
OUTPUT = Path("output/foundation-official")

# K1 blending templates: combine two known parts into one written unit.
BLEND_TEMPLATES = [
    "Join {a} and {b}.\nStudent: {a}{b}",
    "What word do you get from {a} + {b}?\nStudent: {a}{b}",
    "Blend {a} with {b}.\nStudent: {a}{b}",
    "Combine these parts: {a} then {b}.\nStudent: {a}{b}",
    "Put {a} and {b} together.\nStudent: {a}{b}",
    "Read the parts {a} and {b} as one unit.\nStudent: {a}{b}",
]
# K2 meaning templates: bind a symbol to a defined object, then look it up.
MEANING_TEMPLATES = [
    "{sym} = {obj}. What is {sym}?\nStudent: {obj}",
    "Remember: {sym} means {obj}. What does {sym} mean?\nStudent: {obj}",
    "The code {sym} stands for {obj}. Name the object for {sym}.\nStudent: {obj}",
    "In this lesson, {sym} is {obj}. What is {sym}?\nStudent: {obj}",
    "Key: {sym} -> {obj}. Look up {sym}.\nStudent: {obj}",
    "{sym} refers to {obj}. Which object is {sym}?\nStudent: {obj}",
]
CONSONANTS = "mbtdnprskg"
VOWELS = "aeiou"
OBJECTS = ("mango banana orange pawpaw grape plum guava lemon coconut papaya date fig "
           "lion goat hen bird cow frog zebra camel donkey rabbit monkey").split()
SYMBOLS = list("ABCDEFGHJKLMNPQRSTUVWXYZ")


def make_rows(items: list[tuple], templates: list[str], fmt, split: str, prefix: str) -> list[dict]:
    rows, seen = [], set()
    for i, item in enumerate(items):
        text = fmt(item, templates[i % len(templates)])
        norm = " ".join(text.lower().split())
        if norm in seen:
            continue
        seen.add(norm)
        rows.append({
            "id": f"{prefix}-{split}-{i:06d}", "text": text,
            "license": "owner-authorized", "provenance": "deterministic-local-rule",
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
            "stage": "letters", "split": split,
            "family": f"{prefix}:{split}:v1", "template_family": f"{prefix}:{split}:v1",
            "version": "1.0.0", "storage_location": "generated", "approved": True,
            "consent": "owner-authorized deterministic curriculum generation 2026-11-17",
        })
    return rows


def k1_items(rng, n):
    # consonant+vowel syllables; train and dev draw from disjoint consonants
    return [("".join([rng.choice(CONSONANTS), rng.choice(VOWELS)]),
             "".join([rng.choice(CONSONANTS), rng.choice(VOWELS)])) for _ in range(n)]


def k1_fmt(item, template):
    a, b = item
    return template.format(a=a, b=b)


def k2_items(rng, n):
    syms = rng.sample(SYMBOLS, min(len(SYMBOLS), n))
    objs = rng.sample(OBJECTS, min(len(OBJECTS), n))
    return list(zip(syms, objs))


def k2_fmt(item, template):
    sym, obj = item
    return template.format(sym=sym, obj=obj)


@torch.no_grad()
def exam(model, tok, rows, max_new_tokens=16, cue: str = "Student: "):
    """Exact-match exam. Rows may declare ``answer_prefix``; empty means cue-free."""
    was = model.training
    model.eval()
    hits = term = 0
    samples = []
    try:
        for r in rows:
            lines = r["text"].splitlines()
            prefix = r.get("answer_prefix", cue)
            if prefix:
                prompt = "\n".join(lines[:-1]) + "\n" + prefix
                expected = lines[-1].split(":", 1)[1].strip()
            else:
                prompt = "\n".join(lines[:-1]) + "\n"
                expected = lines[-1].strip()
            out = sample(model, tok, prompt, max_new_tokens=max_new_tokens, greedy=True)
            ids = list(out["token_ids"])
            if 2 in ids:
                ids = ids[: ids.index(2)]
            got = tok.decode(ids, errors="replace").strip()
            hit = got == expected
            hits += int(hit)
            term += int(out["terminated"])
            if len(samples) < 8:
                samples.append({"expected": expected, "got": got, "hit": hit})
    finally:
        model.train(was)
    return {"n": len(rows), "hits": hits, "exact_accuracy": round(hits / len(rows), 4),
            "termination_rate": round(term / len(rows), 4), "samples": samples}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["k1", "k2"], required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--count", type=int, default=3000)
    ap.add_argument("--holdout", type=int, default=400)
    ap.add_argument("--threshold", type=float, default=0.95)
    args = ap.parse_args()

    out = OUTPUT / f"{args.stage}-qualified"
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)

    parent = accepted(LEDGER)
    tok = ByteBPE.load(TOKENIZER)
    rng = random.Random(1701 + (1 if args.stage == "k1" else 2))

    if args.stage == "k1":
        # Same symbol pool as training (so the model can produce every character),
        # but disjoint (syllable1, syllable2) COMBINATIONS for the unseen exam.
        syllables = ["".join([c, v]) for c in CONSONANTS for v in VOWELS]
        all_pairs = [(a, b) for a in syllables for b in syllables]
        rng.shuffle(all_pairs)
        n_train = min(args.count, len(all_pairs) - args.holdout)
        tr_items = all_pairs[:n_train]
        dv_items = all_pairs[n_train: n_train + args.holdout]
        if set(tr_items) & set(dv_items) or len(dv_items) < args.holdout:
            raise SystemExit("K1 train/dev combination split failed")
        templates, fmt, prefix, lesson = BLEND_TEMPLATES, k1_fmt, "BLEND", "V2/Academy/K1/blending-qualified"
    else:
        # True in-context lookup: the (symbol -> object) pairing is defined in
        # each row and VARIES across rows, so the student must read the current
        # key instead of memorizing a global symbol->object table. Train and dev
        # use disjoint (symbol, object) pairs; dev pairs are genuinely unseen.
        sym_pool = list("ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz")
        all_pairs = [(s, o) for s in sym_pool for o in OBJECTS]
        rng.shuffle(all_pairs)
        ntr = min(args.count, len(all_pairs) - args.holdout)
        tr_items = all_pairs[:ntr]
        dv_items = all_pairs[ntr:ntr + args.holdout]
        if set(tr_items) & set(dv_items) or len(dv_items) < args.holdout:
            raise SystemExit("K2 train/dev pair split failed")
        templates, fmt, prefix, lesson = MEANING_TEMPLATES, k2_fmt, "MEAN", "V2/Academy/K2/meaning-qualified"

    plan = {
        "schema": "mentra-academy-qualification-plan-v1", "stage": args.stage,
        "lesson_id": lesson, "threshold": args.threshold,
        "train_disjoint_from_dev_operands": True, "shared_templates": len(templates),
        "train_count": args.count, "dev_count": len(dv_items),
        "steps": args.steps, "profile": "foundation", "answer_masked": True,
        "label_source": "deterministic local rule; no teacher model",
    }
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    baseline = exam(LanguageModel(LanguageConfig.foundation()), tok,
                    make_rows(dv_items, templates, fmt, "development", prefix))
    train_rows = make_rows(tr_items, templates, fmt, "train", prefix)
    dev_rows = make_rows(dv_items, templates, fmt, "development", prefix)

    # Rebuild parent sources for replay/retention.
    from k0_official import rebuild_copy_records
    from k0_kicd_exam import load_kicd
    from mentra.data.documents import load_documents
    LITERACY = Path("datasets/curricula/english/pp1_pp2_foundational_literacy_v0.6.0/documents.jsonl")
    reading = []
    for name in ("g1_g3_contextual_reading_v0.7.0", "g1_g3_grounded_narrative_reading_v0.8.0"):
        reading.append(load_documents(Path("datasets/curricula/english") / name / "documents.jsonl"))
    prior_qualified: list[dict] = []
    if args.stage == "k2":
        # Parent is the K1 checkpoint; regenerate its deterministic BLEND sources.
        rng_k1 = random.Random(1702)
        syl = ["".join([c, v]) for c in CONSONANTS for v in VOWELS]
        pairs = [(a, b) for a in syl for b in syl]
        rng_k1.shuffle(pairs)
        ntr = min(3000, len(pairs) - 400)
        k1_train = pairs[:ntr]
        k1_dev = pairs[ntr:ntr + 400]
        prior_qualified = (
            make_rows(k1_train, BLEND_TEMPLATES, k1_fmt, "train", "BLEND")
            + make_rows(k1_dev, BLEND_TEMPLATES, k1_fmt, "development", "BLEND")
        )
    records = (rebuild_copy_records() + load_documents(LITERACY) + load_kicd()
               + [r for group in reading for r in group]
               + prior_qualified + train_rows + dev_rows)
    parent_state = load(parent["checkpoint"])
    available = {d["id"]: d["sha256"] for d in records}
    missing = [(i, h) for i, h, s in parent_state["sources"]["receipts"] if available.get(i) != h]
    if missing:
        raise SystemExit(f"parent receipts missing/changed ({len(missing)}): {missing[:3]}")
    old_ids = tuple(sorted({i for i, h, s in parent_state["sources"]["receipts"] if s == "train"}))
    retention_ids = tuple(sorted({i for i, h, s in parent_state["sources"]["receipts"] if s == "development"}))
    origin = {**parent_state, "replay_ids": old_ids, "retention_ids": retention_ids,
              "parent": {"sha256": parent["checkpoint_sha256"], "weights_sha256": parent["weights_sha256"],
                         "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}

    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8, learning_rate=1e-3,
        eval_every=200, profile="foundation", stages=("letters",),
        lesson_id=lesson, training_ids=tuple(r["id"] for r in train_rows),
        development_ids=tuple(r["id"] for r in dev_rows), answer_masked=True,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0,
    )
    report = train(records, tok, out, opts, _continuation=origin)
    state = load(report["checkpoint"])
    unseen = exam(restore_model(state), tokenizer_from_state(state), dev_rows)

    passed = unseen["exact_accuracy"] >= args.threshold and unseen["termination_rate"] >= 1.0
    reasons = [] if passed else [f"unseen_exam_below_{args.threshold}"]
    qualification = {"schema": "mentra-academy-qualification-v1", "passed": passed,
                     "reasons": reasons, "plan_sha256": plan_sha,
                     "unseen_exact_accuracy": unseen["exact_accuracy"],
                     "unseen_termination_rate": unseen["termination_rate"]}

    # Retention metrics from the trained model on the parent's prior dev sources.
    from mentra.evaluation.language import next_token_metrics
    from mentra.data.documents import windows
    prior = [r for r in records if r["id"] in retention_ids]
    prior_win = windows(prior, tok, 64, split="development")
    after = {"letters": next_token_metrics(restore_model(state), prior_win)}
    before = {"letters": next_token_metrics(restore_model(parent_state), prior_win)}

    with ledger_lock(LEDGER) as directory:
        decision = record_decision(directory, report["checkpoint"], state, before=before,
                                   after=after, policy=RetentionPolicy(), parent=parent,
                                   qualification=qualification)
    result = {"stage": args.stage, "lesson_id": lesson, "checkpoint": report["checkpoint"],
              "step": report["step"], "weights_sha256": report["weights_sha256"],
              "baseline_untrained_unseen": {k: v for k, v in baseline.items() if k != "samples"},
              "unseen_exam": unseen, "threshold": args.threshold,
              "exam_passed": passed, "ledger_status": decision["status"],
              "ledger_reasons": decision["reasons"], "samples": unseen["samples"]}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
