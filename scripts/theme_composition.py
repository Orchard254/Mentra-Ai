"""Steps 5-6: non-school-theme sentence construction and 3-sentence paragraph.

Pre-registered in docs/product/THEME_CONSTRUCTION_PLAN.md and
docs/product/THEME_PARAGRAPH_PLAN.md. Usage:
    python scripts/theme_composition.py --stage construction --steps 2500
    python scripts/theme_composition.py --stage paragraph --steps 2500
Output: output/theme-construction, output/theme-paragraph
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
from greetings_lesson import NAMES_DEV, NAMES_TRAIN, greeting_rows
from kicd_stage_qualified import exam
from semantic_roles import TRAIN_NOUNS, role_rows
from surface_form import PRIOR_EXAMS, cue_free_variant
from transformations import transform_rows
from word_classes import word_class_rows

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
CONSENT = "Owner-authorized original deterministic exercises 2026-11-19."

# Theme names come from the project's own KICD G5–G9 data; word lists are
# original curriculum content, not copied from copyrighted PDFs.
THEMES = {
    "Environment": ("tree river soil air forest flower rain stone".split()),
    "Health and Hygiene": "soap water brush tooth hands food doctor clinic".split(),
    "Our Culture": "dance song story drum cloth family language art".split(),
    "Technology": "phone computer radio screen camera tablet keyboard wire".split(),
    "Culture and Heritage": "museum monument custom festival craft history tradition language".split(),
    "Health and Wellness": "body heart sleep exercise fruit vegetable rest clinic".split(),
    "Career and Life Skills": "job work office money plan goal skill nurse".split(),
    "Environment and Conservation": "forest river tree waste garden animal earth rain".split(),
    "Social Issues": "peace respect safety water food home friend community".split(),
    "Technology and Innovation": "phone computer machine internet camera radio robot screen".split(),
}



def make_doc(ident: str, text: str, split: str, kind: str) -> dict:
    return {
        "id": ident, "text": text, "license": "owner-authorized", "consent": CONSENT,
        "provenance": "theme_composition_v1|" + kind,
        "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
        "stage": "sentences", "split": split,
        "family": f"theme:{kind}:{split}:v1", "template_family": f"theme:{kind}:{split}:v1",
        "version": "1.0.0", "storage_location": f"output/theme-{kind}/data/{split}.jsonl",
        "approved": True, "answer_prefix": "",
    }


def construction_rows(combs: list[tuple[str, str]], split: str) -> list[dict]:
    rows = []
    for a, b in combs:
        prompt = f"Make a sentence: {a} / {b}."
        answer = f"The {a} is important for the {b}."
        rows.append(make_doc(f"tc-{split}-{len(rows):06d}", f"{prompt}\n{answer}", split, "construction"))
    return rows


def paragraph_rows(triples: list[tuple[str, str, str, str]], split: str) -> list[dict]:
    rows = []
    for theme, a, b, c in triples:
        prompt = f"Write three sentences about {theme} using: {a}, {b}, {c}."
        answer = f"The {a} is important. The {b} is useful. The {c} is good."
        rows.append(make_doc(f"tp-{split}-{len(rows):06d}", f"{prompt}\n{answer}", split, "paragraph"))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("construction", "paragraph"))
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--learning-rate", type=float, default=1.5e-4)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--letter-rows", type=int, default=2000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args()

    out = Path(args.out) if args.out else Path(
        "output/theme-construction" if args.stage == "construction" else "output/theme-paragraph")
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)

    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])
    rng = random.Random(42)

    vocab = sorted({w for words in THEMES.values() for w in words})
    all_pairs = [(a, b) for a in TRAIN_NOUNS for b in TRAIN_NOUNS if a != b]
    rng.shuffle(all_pairs)
    triples = []
    for theme, words in THEMES.items():
        for a in words:
            for b in words:
                for c in words:
                    triples.append((theme, a, b, c))
    rng.shuffle(triples)
    construct_combs = [(a, b) for a in vocab for b in vocab if a != b]
    rng.shuffle(construct_combs)

    if args.stage == "construction":
        train_rows = construction_rows(construct_combs[:2000], "train")
        new_exam = construction_rows(construct_combs[2000:2060], "development")
    else:
        train_rows = paragraph_rows(triples[:2000], "train")
        new_exam = paragraph_rows(triples[2000:2060], "development")

    early = []
    for path in EARLY_TRAIN_SETS:
        source = read_jsonl(path)
        rng.shuffle(source)
        early.extend(source[: args.letter_rows // len(EARLY_TRAIN_SETS)])

    cued_train = [r for path in PRIOR_EXAMS.values() for r in read_jsonl(path.parent / "train.jsonl")]
    rehearsal = (cued_train + cue_free_variant(cued_train, "train") + early
                 + greeting_rows(NAMES_TRAIN, "train")
                 + role_rows(all_pairs[:200], "train", agent_only=True)
                 + word_class_rows(all_pairs[:30], "train")
                 + transform_rows(all_pairs[:50], "train"))
    if args.stage == "paragraph":
        rehearsal += construction_rows(construct_combs[:2000], "train")

    prior_exams = {name: read_jsonl(path) for name, path in PRIOR_EXAMS.items()}
    cuefree_dev = cue_free_variant([r for rows in prior_exams.values() for r in rows], "development")
    # Lean guard suite: still unseen combinations, still >=95% bars, but small
    # enough that a full run finishes in reasonable time on CPU.
    greeting_exam = greeting_rows(NAMES_DEV[:5], "development")
    role_exam = role_rows(all_pairs[800:820], "development", agent_only=True)
    wc_exam = word_class_rows(all_pairs[800:805], "development")
    tf_exam = transform_rows(all_pairs[800:810], "development")
    construct_exam = (new_exam if args.stage == "construction" else
                      construction_rows(construct_combs[2000:2060], "development"))

    lesson_id = ("V2/themes/construction" if args.stage == "construction" else "V2/themes/paragraph")
    plan = {
        "schema": "mentra-theme-composition-plan-v1", "lesson_id": lesson_id,
        "parent_lesson": parent["lesson_id"], "stage": args.stage,
        "themes": sorted(THEMES),
        "exams": {args.stage: len(new_exam), "construction": len(construct_exam),
                  "transformations": len(tf_exam), "word_classes": len(wc_exam),
                  "roles": len(role_exam), "greetings": len(greeting_exam),
                  "cue_free": len(cuefree_dev),
                  **{name: len(rows) for name, rows in prior_exams.items()}},
        "threshold": args.threshold, "require_termination": 1.0,
        "optimizer": {"kind": "fresh AdamW on continuation", "learning_rate": args.learning_rate,
                      "steps": args.steps},
        "retention_policy": {"max_loss_increase": 0.40},
    }
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(
        json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    retention_rows = load_prior_records(pstate)
    retention_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))
    records, seen_ids, seen_text = [], set(), set()
    for row_data in retention_rows + rehearsal + train_rows + new_exam:
        key = " ".join(row_data["text"].casefold().split())
        if row_data["id"] in seen_ids or key in seen_text:
            continue
        seen_ids.add(row_data["id"])
        seen_text.add(key)
        records.append(row_data)
    keep = seen_ids
    training_ids = tuple(r["id"] for r in rehearsal + train_rows if r["id"] in keep)
    retention_ids = tuple(i for i in retention_ids if i in keep)

    origin = {**pstate, "replay_ids": (), "retention_ids": retention_ids,
              "parent": {"sha256": parent["checkpoint_sha256"],
                         "weights_sha256": parent["weights_sha256"],
                         "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}
    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8,
        learning_rate=args.learning_rate, eval_every=max(250, args.steps // 10),
        profile="foundation", stages=("letters", "sentences"),
        lesson_id=lesson_id, training_ids=training_ids,
        development_ids=tuple(r["id"] for r in new_exam if r["id"] in keep),
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=3600.0,
    )
    report = train(records, ByteBPE.load(TOKENIZER), out, opts, _continuation=origin)
    state = load(report["checkpoint"])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)
    scores = {
        args.stage: exam(model, tokenizer, new_exam, max_new_tokens=80),
        "construction": exam(model, tokenizer, construct_exam, max_new_tokens=60),
        "transformations": exam(model, tokenizer, tf_exam, max_new_tokens=60),
        "word_classes": exam(model, tokenizer, wc_exam, max_new_tokens=20),
        "roles": exam(model, tokenizer, role_exam, max_new_tokens=40),
        "greetings": exam(model, tokenizer, greeting_exam, max_new_tokens=40),
        "cue_free": exam(model, tokenizer, cuefree_dev, max_new_tokens=80),
        **{name: exam(model, tokenizer, rows, max_new_tokens=80) for name, rows in prior_exams.items()},
    }
    passed = all(s["exact_accuracy"] >= args.threshold and s["termination_rate"] >= 1.0
                 for s in scores.values())
    reasons = [] if passed else [n + "_below_threshold" for n, s in scores.items()
                                 if s["exact_accuracy"] < args.threshold or s["termination_rate"] < 1.0]
    prior_win = windows(retention_rows, ByteBPE.load(TOKENIZER), 64, split="development")
    before = {"letters": next_token_metrics(restore_model(pstate), prior_win)}
    after = {"letters": next_token_metrics(restore_model(state), prior_win)}
    qualification = {"schema": "mentra-academy-qualification-v1", "passed": passed, "reasons": reasons,
                     "plan_sha256": plan_sha,
                     "unseen_exams": {n: {"exact_accuracy": s["exact_accuracy"],
                                          "termination_rate": s["termination_rate"]}
                                      for n, s in scores.items()}}
    decision = {"status": "smoke-test", "reasons": []}
    if not args.no_ledger:
        with ledger_lock(LEDGER) as directory:
            decision = record_decision(directory, report["checkpoint"], state, before=before,
                                       after=after, policy=RetentionPolicy(max_loss_increase=0.40),
                                       parent=parent, qualification=qualification)
    result = {"lesson": lesson_id, "passed": passed, "ledger": decision["status"],
              "ledger_reasons": decision.get("reasons", []),
              "exams": {n: {"n": s["n"], "accuracy": s["exact_accuracy"],
                            "termination": s["termination_rate"]} for n, s in scores.items()},
              "retention_delta": round(after["letters"]["loss"] - before["letters"]["loss"], 3),
              "weights": state["weights_sha256"], "checkpoint": str(report["checkpoint"]),
              "step": report["step"]}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
