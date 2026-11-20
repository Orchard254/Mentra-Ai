"""Smallest readout experiment using the verified teacher micro-update path.

No new parameters, no architecture change, accepted parent unchanged.
Pre-registered by research/role-probe/REPORT.md.
Usage: python scripts/readout_micro_update.py --steps 20
Output: output/readout-micro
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
from mentra.teachers.contracts import VerifiedTeachingTarget, VerifierKind
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions
from mentra.training.teacher_updates import NativeTeacherMicroTrainer

from consolidate_lessons import read_jsonl
from kicd_stage_qualified import exam
from surface_form import PRIOR_EXAMS, cue_free_variant
from role_generalization import TRAIN_WORDS, DEV_WORDS, variant

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
OUT = Path("output/readout-micro")
CONSENT = "Owner-authorized original deterministic exercises 2026-11-20."
CONCEPT = "role-readout"


def row(ident: str, text: str, split: str) -> dict:
    return {
        "id": ident, "text": text, "license": "owner-authorized", "consent": CONSENT,
        "provenance": "readout_micro_v1", "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "language": "en", "stage": "sentences", "split": split,
        "family": f"readout:{split}:v1", "template_family": f"readout:{split}:v1",
        "version": "1.0.0", "storage_location": f"output/readout-micro/data/{split}.jsonl",
        "approved": True, "answer_prefix": "", "concept_id": CONCEPT,
    }


def role_pairs(words: list[str], n: int, seed: int) -> list[tuple]:
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        a, b = rng.sample(words, 2)
        out.append((a, b, rng.randrange(3), rng.randrange(3)))
    return out


def micro_rows(pairs: list[tuple], split: str) -> list[dict]:
    rows = []
    for a, b, ma, mb in pairs:
        A, B = variant(a, ma), variant(b, mb)
        prompt = f"The {A} chased the {B}. Who chased the {B}?"
        rows.append(row(f"rm-{split}-{len(rows):06d}", f"{prompt}\nThe {A}.", split))
    return rows


def load_all_prior(pstate: dict) -> list[dict]:
    needed = {(i, h) for i, h, s in pstate["sources"]["receipts"]}
    seen, texts, rows = set(), set(), []
    for path in Path("output").rglob("*.jsonl"):
        for raw in read_jsonl(path):
            ident = raw.get("id")
            key = " ".join(str(raw.get("text", "")).casefold().split())
            if ident in seen or key in texts or (ident, raw.get("sha256")) not in needed:
                continue
            seen.add(ident)
            texts.add(key)
            rows.append(raw)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--learning-rate", type=float, default=5e-4)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args()

    out = Path(args.out) if args.out else OUT
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])
    tokenizer = ByteBPE.load(TOKENIZER)

    def dedupe(rows: list[dict]) -> list[dict]:
        seen, out_rows = set(), []
        for item in rows:
            key = " ".join(item["text"].casefold().split())
            if key in seen:
                continue
            seen.add(key)
            out_rows.append(item)
        return out_rows

    new_docs = dedupe(micro_rows(role_pairs(TRAIN_WORDS, args.steps, 42), "train"))
    exam_docs = dedupe(micro_rows(role_pairs(DEV_WORDS, 160, 99), "development"))
    prior = load_all_prior(pstate)
    records = prior + new_docs + exam_docs

    plan = {"schema": "mentra-readout-micro-plan-v1",
            "lesson_id": "V2/comprehension/readout-micro",
            "parent_lesson": parent["lesson_id"],
            "mechanism": "verified teacher micro-updates, no new parameters",
            "optimizer_steps": args.steps, "learning_rate": args.learning_rate,
            "exams": {"role": len(exam_docs)},
            "threshold": args.threshold, "retention_policy": {"max_loss_increase": 0.40}}
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(
        json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8,
        learning_rate=args.learning_rate, eval_every=max(1, args.steps // 4),
        profile="foundation", stages=("letters", "sentences"),
        lesson_id=plan["lesson_id"], training_ids=tuple(r["id"] for r in new_docs),
        development_ids=tuple(r["id"] for r in exam_docs), answer_masked=True,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0,
    )
    catalog = tuple(
        VerifiedTeachingTarget(f"target-{i}", CONCEPT, r["id"], VerifierKind.CURRICULUM_ANSWER_KEY)
        for i, r in enumerate(new_docs)
    )
    trainer = NativeTeacherMicroTrainer(records, tokenizer, out / "candidate", opts, LEDGER, catalog)
    evidence = []
    student_id = "mentra-readout"
    for i in range(args.steps):
        targets = (catalog[i],)
        parent_sha = evidence[-1].child_checkpoint_sha256 if evidence else parent["checkpoint_sha256"]
        weights_sha = evidence[-1].child_weights_sha256 if evidence else parent["weights_sha256"]
        evidence.append(trainer.apply_update(student_id, parent_sha, weights_sha, targets))
    checkpoint = trainer.checkpoint_path
    state = load(checkpoint)
    model, tok = restore_model(state), tokenizer_from_state(state)

    scores = {"role": exam(model, tok, exam_docs, max_new_tokens=40)}
    cued = {name: read_jsonl(path) for name, path in PRIOR_EXAMS.items()}
    cf = cue_free_variant([r for rows in cued.values() for r in rows], "development")
    scores["cue_free"] = exam(model, tok, cf, max_new_tokens=80)
    scores.update({name: exam(model, tok, rows, max_new_tokens=80) for name, rows in cued.items()})
    passed = all(s["exact_accuracy"] >= args.threshold and s["termination_rate"] >= 1.0
                 for s in scores.values())
    reasons = [] if passed else [n + "_below_threshold" for n, s in scores.items()
                                 if s["exact_accuracy"] < args.threshold]

    prior_win = windows(prior, tokenizer, 64, split="development")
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
            decision = record_decision(directory, checkpoint, state, before=before, after=after,
                                       policy=RetentionPolicy(), parent=parent,
                                       qualification=qualification)
    result = {"lesson": plan["lesson_id"], "passed": passed, "ledger": decision["status"],
              "ledger_reasons": decision.get("reasons", []),
              "exams": {n: {"n": s["n"], "accuracy": s["exact_accuracy"]} for n, s in scores.items()},
              "retention_delta": round(after["letters"]["loss"] - before["letters"]["loss"], 3),
              "optimizer_steps": len(evidence), "weights": state["weights_sha256"],
              "checkpoint": str(checkpoint)}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
