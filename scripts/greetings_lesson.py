"""Greetings and turn-taking lesson — step 1 of the approved pathway.

Deterministic local greeting rules, disjoint train/held-out names. Rehearses the
four known formats (cued + cue-free) and early letter rows in the same lesson so
prior skills are protected. Pre-registered in docs/product/GREETINGS_PLAN.md.

Usage: python scripts/greetings_lesson.py --steps 500
Output: output/greetings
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

from consolidate_lessons import EARLY_TRAIN_SETS, load_prior_records, read_jsonl
from kicd_stage_qualified import exam
from surface_form import PRIOR_EXAMS, cue_free_variant

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
OUT = Path("output/greetings")
CONSENT = "Owner-authorized deterministic curriculum generation 2026-11-19."

GREETINGS = (
    ("Hello, {name}.", "Hello, teacher."),
    ("Good morning, {name}.", "Good morning, teacher."),
    ("Good afternoon, {name}.", "Good afternoon, teacher."),
    ("Good evening, {name}.", "Good evening, teacher."),
    ("How are you, {name}?", "I am fine, thank you."),
    ("Goodbye, {name}.", "Goodbye, teacher."),
    ("Thank you, {name}.", "You are welcome."),
    ("See you, {name}.", "Goodbye, teacher."),
)
NAMES_TRAIN = ("juma ado wanjiku otieno mary peter john anne "
               "susan daniel grace samuel helen james lucy paul alice ben").split()
NAMES_DEV = "zawadi kamau njoroge achieng owino halima musa zainab kiptoo wairimu".split()


def doc(ident: str, text: str, split: str, name: str, greeting: str) -> dict:
    return {
        "id": ident, "text": text, "license": "owner-authorized", "consent": CONSENT,
        "provenance": "greetings_v1|" + name + "|" + greeting,
        "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
        "stage": "sentences", "split": split,
        "family": f"greetings:{split}:v1",
        "template_family": f"greetings:{greeting}:{split}:v1",
        "version": "1.0.0", "storage_location": f"output/greetings/data/{split}.jsonl",
        "approved": True, "answer_prefix": "",
    }


def greeting_rows(names: list[str], split: str) -> list[dict]:
    rows = []
    for index, (template, answer) in enumerate(GREETINGS):
        for name in names:
            prompt = template.format(name=name)
            rows.append(doc(f"greet-{split}-{len(rows):06d}", f"{prompt}\n{answer}",
                            split, name, str(index)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--learning-rate", type=float, default=5e-4)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--letter-rows", type=int, default=2000)
    ap.add_argument("--out", default=None, help="smoke-test output directory")
    ap.add_argument("--no-ledger", action="store_true", help="skip recording a decision")
    args = ap.parse_args()

    out = Path(args.out) if args.out else OUT
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)

    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])

    train_rows = greeting_rows(NAMES_TRAIN, "train")
    greet_exam = greeting_rows(NAMES_DEV, "development")

    rng = random.Random(42)
    early = []
    for path in EARLY_TRAIN_SETS:
        source = read_jsonl(path)
        rng.shuffle(source)
        early.extend(source[: args.letter_rows // len(EARLY_TRAIN_SETS)])

    cued_train = [r for path in PRIOR_EXAMS.values() for r in read_jsonl(path.parent / "train.jsonl")]
    prior_exams = {name: read_jsonl(path) for name, path in PRIOR_EXAMS.items()}
    cuefree_dev = cue_free_variant([r for rows in prior_exams.values() for r in rows], "development")
    monitor_rows = greet_exam

    plan = {
        "schema": "mentra-greetings-plan-v1",
        "lesson_id": "V2/interaction/greetings",
        "parent_lesson": parent["lesson_id"],
        "greeting_forms": len(GREETINGS),
        "names": {"train": len(NAMES_TRAIN), "held_out": len(NAMES_DEV), "disjoint": True},
        "exams": {"greetings": len(greet_exam), "cue_free": len(cuefree_dev),
                  **{name: len(rows) for name, rows in prior_exams.items()}},
        "threshold": args.threshold, "require_termination": 1.0,
        "optimizer": {"kind": "fresh AdamW on continuation", "learning_rate": args.learning_rate,
                      "steps": args.steps},
        "retention_policy": {"max_loss_increase": 0.25},
        "source_counts": {"train": len(train_rows), "rehearsal_cued": len(cued_train),
                          "rehearsal_cuefree": len(cued_train), "letters": len(early)},
    }
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(
        json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    retention_rows = load_prior_records(pstate)
    retention_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))

    records, seen_ids, seen_text = [], set(), set()
    for row_data in retention_rows + cued_train + cue_free_variant(cued_train, "train") + early + train_rows + monitor_rows:
        key = " ".join(row_data["text"].casefold().split())
        if row_data["id"] in seen_ids or key in seen_text:
            continue
        seen_ids.add(row_data["id"])
        seen_text.add(key)
        records.append(row_data)
    keep = seen_ids
    training_ids = tuple(r["id"] for r in train_rows if r["id"] in keep)
    development_ids = tuple(r["id"] for r in monitor_rows if r["id"] in keep)
    retention_ids = tuple(i for i in retention_ids if i in keep)

    origin = {**pstate, "replay_ids": (), "retention_ids": retention_ids,
              "parent": {"sha256": parent["checkpoint_sha256"],
                         "weights_sha256": parent["weights_sha256"],
                         "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}
    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8,
        learning_rate=args.learning_rate, eval_every=max(250, args.steps // 10),
        profile="foundation", stages=("letters", "sentences"),
        lesson_id=plan["lesson_id"], training_ids=training_ids,
        development_ids=development_ids, answer_masked=True,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0,
    )
    report = train(records, ByteBPE.load(TOKENIZER), out, opts, _continuation=origin)
    state = load(report["checkpoint"])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)

    scores = {
        "greetings": exam(model, tokenizer, greet_exam, max_new_tokens=40),
        "cue_free": exam(model, tokenizer, cuefree_dev, max_new_tokens=80),
        **{name: exam(model, tokenizer, rows, max_new_tokens=80)
           for name, rows in prior_exams.items()},
    }
    passed = all(s["exact_accuracy"] >= args.threshold and s["termination_rate"] >= 1.0
                 for s in scores.values())
    reasons = [] if passed else [name + "_below_threshold" for name, s in scores.items()
                                 if s["exact_accuracy"] < args.threshold or s["termination_rate"] < 1.0]

    prior_win = windows(retention_rows, ByteBPE.load(TOKENIZER), 64, split="development")
    before = {"letters": next_token_metrics(restore_model(pstate), prior_win)}
    after = {"letters": next_token_metrics(restore_model(state), prior_win)}
    qualification = {
        "schema": "mentra-academy-qualification-v1", "passed": passed, "reasons": reasons,
        "plan_sha256": plan_sha,
        "unseen_exams": {name: {"exact_accuracy": s["exact_accuracy"],
                                "termination_rate": s["termination_rate"]}
                         for name, s in scores.items()},
    }
    decision = {"status": "smoke-test", "reasons": []}
    if not args.no_ledger:
        with ledger_lock(LEDGER) as directory:
            decision = record_decision(directory, report["checkpoint"], state, before=before,
                                       after=after, policy=RetentionPolicy(), parent=parent,
                                       qualification=qualification)
    result = {"lesson": plan["lesson_id"], "passed": passed, "ledger": decision["status"],
              "ledger_reasons": decision.get("reasons", []),
              "exams": {name: {"n": s["n"], "accuracy": s["exact_accuracy"],
                               "termination": s["termination_rate"]} for name, s in scores.items()},
              "retention_delta": round(after["letters"]["loss"] - before["letters"]["loss"], 3),
              "weights": state["weights_sha256"], "checkpoint": str(report["checkpoint"]),
              "step": report["step"]}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
