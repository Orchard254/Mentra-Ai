"""Surface-form independence lesson: operation over wording, shape and cue.

Pre-registered in docs/product/SURFACE_FORM_PLAN.md. Train on four request
wordings per operation (both with and without the `Student: ` cue), then gate on
unseen wordings, unseen word pairs, both argument counts, cue-free prompts, the
four prior exams, and the default retention policy. No larger model, frozen
tokenizer, deterministic local labels.

Usage: python scripts/surface_form.py --steps 1500
Output: output/surface-form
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

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
OUT = Path("output/surface-form")
CONSENT = ("The project owner authorized original Mentra Academy educational content "
           "creation and KICD-aligned curriculum preparation on 2026-11-17.")

WORDS = ("cat mat dog sun ball pen cup book fish bird tree car bus hat cow goat hen "
         "mango apple rain water bag door star kite egg pig house farm gate road").split()

SENTENCE_TPL = (
    "Make a sentence with {a} and {b}.",
    "Write a sentence using {a} and {b}.",
    "Use {a} and {b} in a sentence.",
    "Put {a} and {b} into a sentence.",
    "A sentence with {a} and {b}?",          # held out
    "Sentence: {a}, {b}.",                   # held out
    "Build a sentence from {a} and {b}.",
    "Using {a} and {b}, write a sentence.",
    "Write about {a} and {b}.",
    "Create a sentence with {a} and {b}.",
)
PARAGRAPH_TPL = (
    "Write sentences about: {pairs}",
    "Make a paragraph using these pairs: {pairs}",
    "Write a short paragraph about: {pairs}",
    "Write about: {pairs}",
    "Sentences for {pairs}",                 # held out
    "Compose sentences: {pairs}",            # held out
    "Write sentences using: {pairs}",
    "Make sentences with: {pairs}",
    "Put these into sentences: {pairs}",
    "Write a paragraph with: {pairs}",
)
# Held-out wordings are indices 4 and 5 for both operations, unchanged from
# the first attempt. More taught phrasings give the model a chance to abstract
# the operation instead of binding one wording to one answer.
HELD = (4, 5)
TAUGHT = tuple(i for i in range(len(SENTENCE_TPL)) if i not in HELD)
PRIOR_EXAMS = {
    "G1 sentence": Path("output/g1-sentence/data/development.jsonl"),
    "G2 paragraph": Path("output/g2-paragraph-data/development.jsonl"),
    "G3 composition": Path("output/g3-composition/data/development.jsonl"),
    "G4 SMS": Path("output/g4-purposeful/data/development.jsonl"),
}


def row(ident: str, text: str, family: str, tpl: str, split: str, cue: bool) -> dict:
    return {
        "id": ident, "text": text, "license": "owner-authorized", "consent": CONSENT,
        "provenance": "surface_form_v1", "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "language": "en", "stage": "sentences", "split": split,
        "family": f"surface:{family}:{split}:v1",
        "template_family": f"surface:{tpl}:{'cue' if cue else 'nocue'}:{split}:v1",
        "version": "1.0.0", "storage_location": f"output/surface-form/data/{split}.jsonl",
        "approved": True, "answer_prefix": "Student: " if cue else "",
    }


def cue_free_variant(rows: list[dict], split: str) -> list[dict]:
    """Strip the `Student: ` cue from an existing cued lesson source."""
    out = []
    for source in rows:
        lines = source["text"].splitlines()
        prompt = "\n".join(lines[:-1])
        answer = lines[-1].strip().split(":", 1)[1].strip()
        text = f"{prompt}\n{answer}"
        row_data = dict(source)
        row_data.update({
            "id": "cf-" + source["id"], "text": text,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "split": split, "answer_prefix": "",
            "family": source["family"] + ":cuefree",
            "template_family": source["template_family"] + ":cuefree",
            "provenance": "cue_free_variant_v1",
        })
        out.append(row_data)
    return out


def sentence_rows(pairs: list[tuple[str, str]], tpl_indices: tuple[int, ...],
                  cues: tuple[bool, ...], split: str) -> list[dict]:
    out = []
    for a, b in pairs:
        answer = f"The {a} is on the {b}."
        for i in tpl_indices:
            prompt = SENTENCE_TPL[i].format(a=a, b=b)
            for cue in cues:
                text = f"{prompt}\nStudent: {answer}" if cue else f"{prompt}\n{answer}"
                out.append(row(f"sf-sent-{split}-{len(out):06d}", text, "sentence",
                               f"S{i}", split, cue))
    return out


def paragraph_rows(combos: list[tuple[tuple[str, str], ...]], tpl_indices: tuple[int, ...],
                   cues: tuple[bool, ...], split: str) -> list[dict]:
    out = []
    for pairs in combos:
        answer = " ".join(f"The {a} is on the {b}." for a, b in pairs)
        listed = ", ".join(f"{a}/{b}" for a, b in pairs)
        for i in tpl_indices:
            prompt = PARAGRAPH_TPL[i].format(pairs=listed)
            for cue in cues:
                text = f"{prompt}\nStudent: {answer}" if cue else f"{prompt}\n{answer}"
                out.append(row(f"sf-para-{split}-{len(out):06d}", text, "paragraph",
                               f"P{i}", split, cue))
    return out


def combos_from(pairs: list[tuple[str, str]], sizes: tuple[int, ...], limit: int) -> list[tuple[tuple[str, str], ...]]:
    out = []
    for size in sizes:
        for start in range(limit):
            chosen = tuple(pairs[(start + offset) % len(pairs)] for offset in range(size))
            if len({pair for pair in chosen}) == size:
                out.append(chosen)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--learning-rate", type=float, default=5e-4)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--letter-rows", type=int, default=2000,
                    help="stratified K0/K1/K2 TRAIN rows rehearsed in the mix")
    ap.add_argument("--cue-only", action="store_true",
                    help="narrow lesson: remove the Student: cue from the four known formats only")
    ap.add_argument("--out", default=None, help="smoke-test output directory")
    ap.add_argument("--no-ledger", action="store_true", help="skip recording a decision")
    args = ap.parse_args()

    out = Path(args.out) if args.out else OUT
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)

    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])

    # Disjoint ordered word pairs; no pair appears in both train and exam data.
    all_pairs = [(a, b) for a in WORDS for b in WORDS if a != b]
    rng = random.Random(42)
    rng.shuffle(all_pairs)
    train_pairs, dev_pairs = all_pairs[:200], all_pairs[500:540]
    all_tpl = tuple(range(len(SENTENCE_TPL)))

    # Rehearse the earliest skill inside the 85% training share; prior lessons
    # alone (15% replay) did not stop letter loss from collapsing.
    early = []
    for path in EARLY_TRAIN_SETS:
        source = read_jsonl(path)
        rng.shuffle(source)
        early.extend(source[: args.letter_rows // len(EARLY_TRAIN_SETS)])

    cued_dev = tuple(path.parent / "train.jsonl" for path in PRIOR_EXAMS.values())
    if args.cue_only:
        # Narrow, achievable goal: keep the four known formats and operations,
        # teach them without the Student: cue, gate on held-out words.
        lesson_id = "V2/KICD/surface-form/cue-free"
        cued_train = [r for path in cued_dev for r in read_jsonl(path)]
        # Rehearse both turn shapes: cue-free teaches the new behavior, cued
        # rows keep the four previously accepted exams from regressing.
        train_rows = cued_train + cue_free_variant(cued_train, "train") + early
        wording_exam = []
        count_exam = []
        cuefree_exam = cue_free_variant([r for path in PRIOR_EXAMS.values() for r in read_jsonl(path)],
                                        "development")
    else:
        lesson_id = "V2/KICD/surface-form/independence"
        train_rows = (
            sentence_rows(train_pairs, TAUGHT, (True, False), "train")
            + paragraph_rows(combos_from(train_pairs, (2, 3), 60), TAUGHT, (True, False), "train")
        )
        train_rows.extend(early)
        wording_exam = (
            sentence_rows(dev_pairs, HELD, (True,), "development")
            + paragraph_rows(combos_from(dev_pairs, (2, 3), 20), HELD, (True,), "development")
        )
        count_exam = paragraph_rows(combos_from(dev_pairs, (2, 3), 20), all_tpl, (True,), "development")
        cuefree_exam = (
            sentence_rows(dev_pairs, TAUGHT, (False,), "development")
            + paragraph_rows(combos_from(dev_pairs, (2, 3), 20), TAUGHT, (False,), "development")
        )
    prior_exams = {name: read_jsonl(path) for name, path in PRIOR_EXAMS.items()}
    monitor_rows = cuefree_exam if args.cue_only else wording_exam

    plan = {
        "schema": "mentra-surface-form-plan-v1",
        "lesson_id": lesson_id,
        "parent_lesson": parent["lesson_id"],
        "word_pairs": {"train": len(train_pairs), "held_out": len(dev_pairs), "disjoint": True},
        "wordings": {"taught": len(TAUGHT), "held_out": len(HELD), "held_indices": list(HELD)},
        "letter_rehearsal_rows": len(early),
        "exams": {
            **({} if args.cue_only else {"unseen_wording": len(wording_exam),
                                         "argument_count": len(count_exam)}),
            "cue_free": len(cuefree_exam),
            **{name: len(rows) for name, rows in prior_exams.items()},
        },
        "threshold": args.threshold, "require_termination": 1.0,
        "optimizer": {"kind": "fresh AdamW on continuation", "learning_rate": args.learning_rate,
                      "steps": args.steps},
        "retention_policy": {"max_loss_increase": 0.25},
        "source_counts": {"train": len(train_rows), "monitor": len(wording_exam)},
    }
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(
        json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    # Prior lessons are replayed (15%); their development rows measure retention.
    replay_ids = tuple(row["id"] for path in (
        Path("output/g1-sentence/data/train.jsonl"),
        Path("output/g2-paragraph-data/train.jsonl"),
        Path("output/g3-composition/data/train.jsonl"),
        Path("output/g4-purposeful/data/train.jsonl"),
    ) for row in read_jsonl(path))
    replay_rows = [r for path in (
        Path("output/g1-sentence/data/train.jsonl"),
        Path("output/g2-paragraph-data/train.jsonl"),
        Path("output/g3-composition/data/train.jsonl"),
        Path("output/g4-purposeful/data/train.jsonl"),
    ) for r in read_jsonl(path)]
    retention_rows = load_prior_records(pstate)
    retention_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))

    records, seen_ids, seen_text = [], set(), set()
    for doc in retention_rows + replay_rows + train_rows + monitor_rows:
        key = " ".join(doc["text"].casefold().split())
        if doc["id"] in seen_ids or key in seen_text:
            continue
        seen_ids.add(doc["id"])
        seen_text.add(key)
        records.append(doc)
    keep = seen_ids
    training_ids = tuple(r["id"] for r in train_rows if r["id"] in keep)
    replay_ids = tuple(i for i in replay_ids if i in keep)
    if args.cue_only:
        # Every cued source is already in the training mix; declaring it again
        # as replay would double-count it. Explicit rehearsal of cued + cue-free
        # + letter rows replaces the 15% replay channel for this lesson.
        replay_ids = tuple(i for i in replay_ids if i not in set(training_ids))
    retention_ids = tuple(i for i in retention_ids if i in keep)
    if set(training_ids) & set(replay_ids):
        raise SystemExit("train and replay sources overlap")

    origin = {**pstate, "replay_ids": replay_ids, "retention_ids": retention_ids,
              "parent": {"sha256": parent["checkpoint_sha256"],
                         "weights_sha256": parent["weights_sha256"],
                         "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}
    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8,
        learning_rate=args.learning_rate, eval_every=max(250, args.steps // 10),
        profile="foundation", stages=("letters", "sentences"),
        lesson_id=plan["lesson_id"], training_ids=training_ids,
        development_ids=tuple(r["id"] for r in monitor_rows if r["id"] in keep),
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=3600.0,
    )
    report = train(records, ByteBPE.load(TOKENIZER), out, opts, _continuation=origin)
    state = load(report["checkpoint"])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)

    scores = {
        **({} if args.cue_only else {
            "unseen_wording": exam(model, tokenizer, wording_exam, max_new_tokens=80),
            "argument_count": exam(model, tokenizer, count_exam, max_new_tokens=80),
        }),
        "cue_free": exam(model, tokenizer, cuefree_exam, max_new_tokens=80),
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
    policy = RetentionPolicy()
    decision = {"status": "smoke-test", "reasons": []}
    if not args.no_ledger:
        with ledger_lock(LEDGER) as directory:
            decision = record_decision(directory, report["checkpoint"], state, before=before,
                                       after=after, policy=policy, parent=parent,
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
