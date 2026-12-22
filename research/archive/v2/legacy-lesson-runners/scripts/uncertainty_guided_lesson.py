"""Uncertainty-guided retention repair (pre-registered in UNCERTAINTY_GUIDED_REPAIR.md).

The accepted student's own answers select the lesson: patient questions it
answers "I do not know." despite the answer being present, and two-fact
verifications it answers incorrectly. No exam item enters training.
Usage: python scripts/uncertainty_guided_lesson.py --steps 3500
Output: output/uncertainty-guided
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
from mentra.inference.language import sample
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from consolidate_lessons import EARLY_TRAIN_SETS, load_prior_records, read_jsonl
from context_facts import FORMS, PURPOSES, fact_rows
from context_passages import passage_rows
from greetings_lesson import NAMES_DEV, NAMES_TRAIN, greeting_rows
from kicd_stage_qualified import exam
from semantic_roles import NOUNS as SR_NOUNS, role_rows
from surface_form import PRIOR_EXAMS, cue_free_variant
from theme_composition import THEMES, construction_rows, paragraph_rows
from transformations import transform_rows
from word_classes import word_class_rows

import negative_facts as nf
import role_generalization as rg

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
OUT = Path("output/uncertainty-guided")
CONSENT = "Owner-authorized original deterministic exercises 2026-11-21."


def doc(ident: str, text: str, split: str) -> dict:
    return {
        "id": ident, "text": text, "license": "owner-authorized", "consent": CONSENT,
        "provenance": "uncertainty_guided_v1", "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "language": "en", "stage": "sentences", "split": split,
        "family": f"ugg:{split}:v1", "template_family": f"ugg:{split}:v1",
        "version": "1.0.0", "storage_location": f"output/uncertainty-guided/data/{split}.jsonl",
        "approved": True, "answer_prefix": "",
    }


def partition_nouns(nouns: tuple[str, ...], *, seed: int = 101) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Create disjoint probe and exam vocabularies; neither set can leak into the other."""
    values = list(sorted(set(nouns)))
    if len(values) < 6:
        raise ValueError("at least six distinct nouns are required for disjoint probe/exam pools")
    random.Random(seed).shuffle(values)
    midpoint = len(values) // 2
    probe, exam = tuple(sorted(values[:midpoint])), tuple(sorted(values[midpoint:]))
    if set(probe) & set(exam) or set(probe) | set(exam) != set(values):
        raise RuntimeError("noun partition failed disjointness/completeness checks")
    return probe, exam


PROBE_NOUNS, EXAM_NOUNS = partition_nouns(SR_NOUNS)


def patient_rows(pairs: list[tuple], split: str, tag: str = "pt") -> list[dict]:
    rows = []
    for a, b in pairs:
        text = f"The {a} chased the {b}. Who did the {a} chase?\nThe {b}."
        rows.append(doc(f"{tag}-{split}-{len(rows):06d}", text, split))
    return rows


def make_twofact_items(seed: int, n: int) -> list[tuple]:
    rng = random.Random(seed)
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    items = []
    while len(items) < n:
        s1, s2 = rng.sample(vocab, 2)
        p1, p2 = rng.sample(PURPOSES, 2)
        f1, f2 = rng.randrange(len(FORMS)), rng.randrange(len(FORMS))
        if f1 == f2:
            continue
        tgt = rng.choice((1, 2))
        ans = "yes" if rng.random() < 0.5 else "no"
        items.append((s1, p1, f1, s2, p2, f2, tgt, ans))
    return items


def probe_bad(model, tok, rows: list[dict], max_new_tokens: int) -> list[dict]:
    """Rows the model gets wrong — the uncertainty signal that selects the lesson."""
    bad = []
    for r in rows:
        lines = r["text"].splitlines()
        out = sample(model, tok, "\n".join(lines[:-1]) + "\n",
                     max_new_tokens=max_new_tokens, greedy=True)
        ids = list(out["token_ids"])
        if 2 in ids:
            ids = ids[: ids.index(2)]
        got = tok.decode(ids, errors="replace").strip()
        if got != lines[-1].strip():
            bad.append(r)
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--learning-rate", type=float, default=1.5e-4)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--letter-rows", type=int, default=1500)
    ap.add_argument("--probe-patient", type=int, default=300, help="patient-question probe pool")
    ap.add_argument("--probe-twofact", type=int, default=400, help="two-fact probe pool")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args()

    out = Path(args.out) if args.out else OUT
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)

    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])

    # ---- 1. Probe the parent; its errors select the lesson (no gradients) ----
    pmodel, ptok = restore_model(pstate), tokenizer_from_state(pstate)
    pmodel.eval()
    prng = random.Random(101)
    patient_pairs = [prng.sample(PROBE_NOUNS, 2) for _ in range(args.probe_patient)]
    patient_bad = probe_bad(pmodel, ptok, patient_rows(patient_pairs, "train", "ptp"), 12)

    pool_items = make_twofact_items(202, args.probe_twofact)
    pool_rows = nf.build_mirrored(pool_items, "train")
    bad_rows = probe_bad(pmodel, ptok, pool_rows, 8)
    bad_idx = {r["id"]: i for i, r in enumerate(pool_rows)}
    selected_items = [pool_items[bad_idx[r["id"]]] for r in bad_rows]

    arng = random.Random(303)
    abst_items = []
    while len(abst_items) < 1500:
        a, b, z = arng.sample(PROBE_NOUNS, 3)
        abst_items.append((a, b, z, 0, 0))
    abst_train = rg.abstain_contrast_rows(abst_items, "train", "uac")

    train_rows = nf.build_contrast(selected_items, "train")
    # Error-selected rows teach the decision; a full contrast rehearsal restores
    # the previously accepted two-fact skill those errors could not cover.
    twofact_rehearsal = nf.build_contrast(make_twofact_items(808, 3000), "train")
    for r in twofact_rehearsal:
        r["id"] = r["id"].replace("nc-train-", "ncr-train-")
    new_exam = nf.build_mirrored(make_twofact_items(505, 60), "development")
    print(f"probe selected {len(patient_bad)} patient false-abstentions, "
          f"{len(selected_items)} two-fact errors", flush=True)

    # ---- 2. Full rehearsal of accepted skills + the uncertainty-selected rows ----
    rng = random.Random(42)
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    all_pairs = [(a, b) for a in PROBE_NOUNS for b in PROBE_NOUNS if a != b]
    rng.shuffle(all_pairs)
    exam_pairs = [(a, b) for a in EXAM_NOUNS for b in EXAM_NOUNS if a != b]
    rng.shuffle(exam_pairs)
    construct_combs = [(a, b) for a in vocab for b in vocab if a != b]
    rng.shuffle(construct_combs)
    triples = [(t, a, b, c) for t, ws in THEMES.items() for a in ws for b in ws for c in ws]
    rng.shuffle(triples)
    single_combs = [(s, p, f) for s in vocab for p in PURPOSES for f in range(len(FORMS))]
    rng.shuffle(single_combs)
    passage_items = []
    while len(passage_items) < 500:
        s1, s2 = rng.sample(vocab, 2)
        f1, f2 = rng.randrange(len(FORMS)), rng.randrange(len(FORMS))
        if f1 == f2:
            continue
        passage_items.append((s1, rng.choice(PURPOSES), f1, s2, rng.choice(PURPOSES), f2,
                              rng.choice((1, 2))))
    cued_train = [r for path in PRIOR_EXAMS.values() for r in read_jsonl(path.parent / "train.jsonl")]
    early = []
    for path in EARLY_TRAIN_SETS:
        source = read_jsonl(path)
        rng.shuffle(source)
        early.extend(source[: args.letter_rows // len(EARLY_TRAIN_SETS)])

    rehearsal = (cued_train + cue_free_variant(cued_train, "train") + early
                 + greeting_rows(NAMES_TRAIN, "train")
                 + role_rows(all_pairs[:300], "train")
                 + word_class_rows(all_pairs[:20], "train")
                 + transform_rows(all_pairs[:200], "train")
                 + construction_rows(construct_combs[:400], "train")
                 + paragraph_rows(triples[:400], "train")
                 + fact_rows(single_combs[:600], "train")
                 + passage_rows(passage_items[:400], "train")
                 + twofact_rehearsal + patient_bad + abst_train)

    # ---- 3. Held-out exams, including the two regressed skills ----
    prior_exams = {name: read_jsonl(path) for name, path in PRIOR_EXAMS.items()}
    cuefree_dev = cue_free_variant([r for rows in prior_exams.values() for r in rows], "development")
    perng = random.Random(606)
    pepairs = [perng.sample(EXAM_NOUNS, 2) for _ in range(100)]
    patient_exam = patient_rows(pepairs, "development", "pte")
    abstain_exam = rg.abstain_exam_rows(EXAM_NOUNS, 60, "development", "uae", 707)
    greeting_exam = greeting_rows(NAMES_DEV[:5], "development")
    role_exam = role_rows(exam_pairs[:20], "development")
    wc_exam = word_class_rows(exam_pairs[20:25], "development")
    tf_exam = transform_rows(exam_pairs[25:35], "development")
    construct_exam = construction_rows(construct_combs[2000:2060], "development")
    paragraph_exam = paragraph_rows(triples[2000:2060], "development")
    fact_exam = fact_rows(single_combs[1800:1860], "development")
    passage_exam = passage_rows(passage_items[400:460], "development")

    plan = {
        "schema": "mentra-uncertainty-guided-plan-v1", "lesson_id": "V2/comprehension/uncertainty-repair",
        "parent_lesson": parent["lesson_id"],
        "selection": {"patient_false_abstentions": len(patient_bad),
                      "twofact_errors": len(selected_items), "mechanism": "parent's own wrong answers"},
        "exams": {"verify": len(new_exam), "patient": len(patient_exam),
                  "abstain": len(abstain_exam), "passages": len(passage_exam), "facts": len(fact_exam),
                  "construction": len(construct_exam), "paragraph": len(paragraph_exam),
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
        lesson_id=plan["lesson_id"], training_ids=training_ids,
        development_ids=tuple(r["id"] for r in new_exam if r["id"] in keep),
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=3600.0,
    )
    report = train(records, ByteBPE.load(TOKENIZER), out, opts, _continuation=origin)
    print(f"training done at step {report['step']}; running exams", flush=True)
    state = load(report["checkpoint"])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)
    scores = {
        "verify": exam(model, tokenizer, new_exam, max_new_tokens=20),
        "patient": exam(model, tokenizer, patient_exam, max_new_tokens=40),
        "abstain": exam(model, tokenizer, abstain_exam, max_new_tokens=40),
        "passages": exam(model, tokenizer, passage_exam, max_new_tokens=40),
        "facts": exam(model, tokenizer, fact_exam, max_new_tokens=30),
        "construction": exam(model, tokenizer, construct_exam, max_new_tokens=60),
        "paragraph": exam(model, tokenizer, paragraph_exam, max_new_tokens=80),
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
    result = {"lesson": plan["lesson_id"], "passed": passed, "ledger": decision["status"],
              "ledger_reasons": decision.get("reasons", []),
              "selection": plan["selection"],
              "exams": {n: {"n": s["n"], "accuracy": s["exact_accuracy"],
                            "termination": s["termination_rate"]} for n, s in scores.items()},
              "retention_delta": round(after["letters"]["loss"] - before["letters"]["loss"], 3),
              "weights": state["weights_sha256"], "checkpoint": str(report["checkpoint"]),
              "step": report["step"]}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
