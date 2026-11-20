"""Readout experiment via the native verified teacher-update mechanism in train().

Uses the same `_teacher_update` contract as NativeTeacherMicroTrainer, with only
resolvable replay/retention sources. No new parameters or architecture change.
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

from consolidate_lessons import load_prior_records, read_jsonl
from kicd_stage_qualified import exam
from surface_form import PRIOR_EXAMS, cue_free_variant
from role_generalization import TRAIN_WORDS, DEV_WORDS, variant

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
OUT = Path("output/readout-update")
CONSENT = "Owner-authorized original deterministic exercises 2026-11-20."
CONCEPT = "role-readout"


def row(ident: str, text: str, split: str) -> dict:
    return {"id": ident, "text": text, "license": "owner-authorized", "consent": CONSENT,
            "provenance": "readout_update_v1", "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "language": "en", "stage": "sentences", "split": split,
            "family": f"readout:{split}:v1", "template_family": f"readout:{split}:v1",
            "version": "1.0.0", "storage_location": f"output/readout-update/data/{split}.jsonl",
            "approved": True, "answer_prefix": "", "concept_id": CONCEPT}


def role_rows(words: list[str], n: int, seed: int, split: str) -> list[dict]:
    rng = random.Random(seed)
    rows, seen = [], set()
    while len(rows) < n:
        a, b = rng.sample(words, 2)
        ma, mb = rng.randrange(3), rng.randrange(3)
        A, B = variant(a, ma), variant(b, mb)
        text = f"The {A} chased the {B}. Who chased the {B}?\nThe {A}."
        key = " ".join(text.casefold().split())
        if key in seen:
            continue
        seen.add(key)
        rows.append(row(f"ru-{split}-{len(rows):06d}", text, split))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--learning-rate", type=float, default=5e-4)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--single-call", action="store_true", help="one verified update over all sources")
    args = ap.parse_args()
    out = Path(args.out) if args.out else OUT
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])
    n_sources = args.steps if args.single_call else args.steps
    new_docs = role_rows(TRAIN_WORDS, n_sources, 42, "train")
    exam_docs = role_rows(DEV_WORDS, 120, 99, "development")
    retention = load_prior_records(pstate)
    replay = [r for path in PRIOR_EXAMS.values() for r in read_jsonl(path.parent / "train.jsonl")]
    retention_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))
    replay_ids = tuple(r["id"] for r in replay)

    plan = {"schema": "mentra-readout-update-plan-v1", "lesson_id": "V2/comprehension/readout-update",
            "parent_lesson": parent["lesson_id"], "mechanism": "native verified teacher updates, no new params",
            "steps": args.steps, "learning_rate": args.learning_rate, "threshold": args.threshold,
            "exams": {"role": len(exam_docs)}, "retention_policy": {"max_loss_increase": 0.40}}
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    records, seen, texts = [], set(), set()
    for item in retention + replay + new_docs + exam_docs:
        key = " ".join(item["text"].casefold().split())
        if item["id"] in seen or key in texts:
            continue
        seen.add(item["id"])
        texts.add(key)
        records.append(item)
    keep = seen
    training_ids = tuple(r["id"] for r in new_docs if r["id"] in keep)
    retention_ids = tuple(i for i in retention_ids if i in keep)
    replay_ids = tuple(i for i in replay_ids if i in keep)

    origin = {**pstate, "replay_ids": replay_ids, "retention_ids": retention_ids,
              "parent": {"sha256": parent["checkpoint_sha256"], "weights_sha256": parent["weights_sha256"],
                         "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}
    opts = LanguageOptions(total_steps=args.steps, sequence_length=64, batch_size=1,
                           learning_rate=args.learning_rate,
                           eval_every=max(1, args.steps // 5) if args.single_call else 1,
                           profile="foundation",
                           stages=("letters", "sentences"), lesson_id=plan["lesson_id"],
                           training_ids=training_ids, development_ids=tuple(r["id"] for r in exam_docs),
                           answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
                           max_runtime_seconds=3600.0)

    checkpoint = None
    if args.single_call:
        ids = tuple(r["id"] for r in new_docs)
        update = {"sequence": 1, "action": "request_weight_update", "concept_id": CONCEPT,
                  "target_ids": ["readout-target"], "source_ids": list(ids),
                  "source_sha256": {r["id"]: r["sha256"] for r in new_docs},
                  "optimizer_step_start": 1, "optimizer_step_end": args.steps}
        report = train(records, ByteBPE.load(TOKENIZER), out, opts, _continuation=origin,
                       _micro_training_ids=ids, _teacher_update=update)
        checkpoint = Path(report["checkpoint"])
    else:
        for step in range(1, args.steps + 1):
            source = new_docs[(step - 1) % len(new_docs)]
            update = {"sequence": step, "action": "request_weight_update", "concept_id": CONCEPT,
                      "target_ids": [f"target-{step}"], "source_ids": [source["id"]],
                      "source_sha256": {source["id"]: source["sha256"]},
                      "optimizer_step_start": step, "optimizer_step_end": step}
            kwargs = {"stop_after": step, "_micro_training_ids": (source["id"],), "_teacher_update": update}
            if checkpoint is None:
                kwargs["_continuation"] = origin
            else:
                kwargs["resume_from"] = checkpoint
            report = train(records, ByteBPE.load(TOKENIZER), out, opts, **kwargs)
            checkpoint = Path(report["checkpoint"])

    state = load(checkpoint)
    model, tok = restore_model(state), tokenizer_from_state(state)
    scores = {"role": exam(model, tok, exam_docs, max_new_tokens=40)}
    cued = {name: read_jsonl(path) for name, path in PRIOR_EXAMS.items()}
    cf = cue_free_variant([r for rows in cued.values() for r in rows], "development")
    scores["cue_free"] = exam(model, tok, cf, max_new_tokens=80)
    scores.update({n: exam(model, tok, rows, max_new_tokens=80) for n, rows in cued.items()})
    passed = all(s["exact_accuracy"] >= args.threshold and s["termination_rate"] >= 1.0 for s in scores.values())
    reasons = [] if passed else [n + "_below_threshold" for n, s in scores.items() if s["exact_accuracy"] < args.threshold]
    prior_win = windows(retention, ByteBPE.load(TOKENIZER), 64, split="development")
    before = {"letters": next_token_metrics(restore_model(pstate), prior_win)}
    after = {"letters": next_token_metrics(restore_model(state), prior_win)}
    qual = {"schema": "mentra-academy-qualification-v1", "passed": passed, "reasons": reasons,
            "plan_sha256": plan_sha,
            "unseen_exams": {n: {"exact_accuracy": s["exact_accuracy"],
                                  "termination_rate": s["termination_rate"]} for n, s in scores.items()}}
    decision = {"status": "smoke-test", "reasons": []}
    if not args.no_ledger:
        with ledger_lock(LEDGER) as directory:
            decision = record_decision(directory, checkpoint, state, before=before, after=after,
                                       policy=RetentionPolicy(), parent=parent, qualification=qual)
    result = {"lesson": plan["lesson_id"], "passed": passed, "ledger": decision["status"],
              "ledger_reasons": decision.get("reasons", []),
              "exams": {n: {"n": s["n"], "accuracy": s["exact_accuracy"]} for n, s in scores.items()},
              "retention_delta": round(after["letters"]["loss"] - before["letters"]["loss"], 3),
              "weights": state["weights_sha256"], "checkpoint": str(checkpoint)}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
