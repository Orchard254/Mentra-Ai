"""Byte-decomposition answer supervision — pre-registered in BYTE_DECOMPOSITION_PLAN.md.

Supervise unfamiliar-noun role TRAIN answers as single-byte token sequences (IDs
4-259, which round-trip exactly) so the tied head learns to emit arbitrary byte
strings, bypassing the frequent-merged-token attractor. Implemented as a runtime
wrapper on mentra.training.language.answer_windows — touches NO fingerprinted
source bytes; no new params/tokenizer/architecture.
Usage: python scripts/byte_decomposition_lesson.py --steps 3500
Output: output/byte-decomposition
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.curriculum.planner import RetentionPolicy, accepted, ledger_lock, record_decision
from mentra.data.documents import answer_windows as original_answer_windows
from mentra.data.documents import windows
from mentra.evaluation.language import next_token_metrics
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train
import mentra.training.language as train_mod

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
import novel_token_roles as ntr
import role_generalization as rg

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
OUT = Path("output/byte-decomposition")
BYTE_OFFSET = 4


def byte_answer_ids(tokenizer: ByteBPE, answer: str) -> list[int]:
    """Single-byte token sequence for a string; round-trips exactly, no merges."""
    return [b + BYTE_OFFSET for b in answer.encode('utf-8')]


def make_byte_wrapper(byte_ids_by_doc: dict[str, list[int]]):
    """Return a wrapper that re-encodes selected TRAIN answers as single bytes."""
    def wrapped(records, tok, length, *, split, answer_prefix='Student: '):
        if split != 'train' or not byte_ids_by_doc:
            return original_answer_windows(records, tok, length, split=split,
                                           answer_prefix=answer_prefix)
        # Rebuild the answer_windows loop with byte-encoded answers for selected rows.
        import torch
        # Delegate ALL non-byte docs in ONE batched call (identical rows/labels) instead
        # of one tiny call per doc — the latter was O(n) re-validations and took tens of
        # minutes. Store by id, then reassemble in the ORIGINAL records order for
        # determinism (sample_rows samples by window index).
        plain = [d for d in records if d['id'] not in byte_ids_by_doc]
        plain_by_id: dict[str, tuple[list, list]] = {}
        if plain:
            batched = original_answer_windows(plain, tok, length, split=split,
                                              answer_prefix=answer_prefix)
            for i, ident in enumerate(batched.document_ids):
                plain_by_id[ident] = (batched.inputs[i].tolist(), batched.targets[i].tolist())
        rows, labels, identities = [], [], []
        for doc in records:
            if doc['id'] not in byte_ids_by_doc:
                pr, pl = plain_by_id[doc['id']]
                rows.append(pr)
                labels.append(pl)
                identities.append(doc['id'])
                continue
            lines = doc['text'].splitlines()
            cue = doc.get('answer_prefix', answer_prefix)
            if cue:
                last = lines[-1].strip()
                if not last.startswith(cue) or ':' not in last:
                    raise ValueError('byte row lacks student cue')
                prompt = '\n'.join(lines[:-1]) + '\n' + cue
            else:
                prompt = '\n'.join(lines[:-1]) + '\n'
            prompt_ids = tok.encode(prompt)
            answer_ids = byte_ids_by_doc[doc['id']]
            full = [1, *prompt_ids, *answer_ids, 2]
            x, y = full[:-1], full[1:]
            y = [0] * len(prompt_ids) + y[len(prompt_ids):]
            if len(x) != len(y) or len(x) < 2:
                raise ValueError('byte answer alignment failed')
            if len(x) > length:
                cut = len(x) - length
                x, y = x[cut:], y[cut:]
            if not any(label != 0 for label in y) or 2 not in y:
                raise ValueError('byte answer lost in truncation')
            pad = length - len(x)
            rows.append(x + [0] * pad)
            labels.append(y + [0] * pad)
            identities.append(doc['id'])
        from mentra.data.documents import Windows
        return Windows(torch.tensor(rows, dtype=torch.long), torch.tensor(labels, dtype=torch.long),
                       tuple(identities), hashlib.sha256(json.dumps(identities).encode()).hexdigest())
    return wrapped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--learning-rate", type=float, default=1.5e-4)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--letter-rows", type=int, default=1500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args()

    out = Path(args.out) if args.out else OUT
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)

    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])

    train_combos, dev_combos = ntr.composed_pairs(11)
    train_rows = ntr.build_split(train_combos, 1800, "train", "bct", 21)
    new_exam = ntr.build_split(dev_combos, 120, "development", "bce", 22)

    rng = random.Random(42)
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    all_pairs = [(a, b) for a in SR_NOUNS for b in SR_NOUNS if a != b]
    rng.shuffle(all_pairs)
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

    abst_items = []
    arng = random.Random(303)
    while len(abst_items) < 800:
        a, b, z = arng.sample(SR_NOUNS, 3)
        abst_items.append((a, b, z, 0, 0))
    twofact = nf.build_contrast(make_twofact(808, 2000), "train")
    for r in twofact:
        r["id"] = r["id"].replace("nc-train-", "bct2f-train-")

    rehearsal = (cued_train + cue_free_variant(cued_train, "train") + early
                 + greeting_rows(NAMES_TRAIN, "train")
                 + role_rows(all_pairs[:300], "train")
                 + word_class_rows(all_pairs[:20], "train")
                 + transform_rows(all_pairs[:200], "train")
                 + construction_rows(construct_combs[:400], "train")
                 + paragraph_rows(triples[:400], "train")
                 + fact_rows(single_combs[:600], "train")
                 + passage_rows(passage_items[:400], "train")
                 + twofact + rg.abstain_contrast_rows(abst_items, "train", "bca"))

    prior_exams = {name: read_jsonl(path) for name, path in PRIOR_EXAMS.items()}
    cuefree_dev = cue_free_variant([r for rows in prior_exams.values() for r in rows], "development")
    abst_exam = rg.abstain_exam_rows(SR_NOUNS, 60, "development", "bcae", 707)
    verify_exam = nf.build_mirrored(make_twofact(505, 60), "development")
    greeting_exam = greeting_rows(NAMES_DEV[:5], "development")
    role_exam = role_rows(all_pairs[800:820], "development")
    wc_exam = word_class_rows(all_pairs[800:805], "development")
    tf_exam = transform_rows(all_pairs[800:810], "development")
    construct_exam = construction_rows(construct_combs[2000:2060], "development")
    paragraph_exam = paragraph_rows(triples[2000:2060], "development")
    fact_exam = fact_rows(single_combs[1800:1860], "development")
    passage_exam = passage_rows(passage_items[400:460], "development")

    # Which TRAIN rows get byte-encoded answers? The novel-noun role rows only.
    tok = ByteBPE.load(TOKENIZER)
    byte_ids_by_doc = {}
    for row in train_rows:
        answer = row['text'].splitlines()[-1].strip()
        ids = byte_answer_ids(tok, answer)
        if len(ids) + len(tok.encode('\n'.join(row['text'].splitlines()[:-1]) + '\n')) + 2 <= 64:
            byte_ids_by_doc[row['id']] = ids
    print(f'byte-encoded TRAIN rows: {len(byte_ids_by_doc)}/{len(train_rows)}', flush=True)

    plan = {
        "schema": "mentra-byte-decomposition-v1", "lesson_id": "V2/comprehension/byte-decomposition",
        "parent_lesson": parent["lesson_id"],
        "mechanism": "byte-encoded answer supervision for unfamiliar-noun role rows (runtime wrapper)",
        "byte_encoded_rows": len(byte_ids_by_doc), "train_rows": len(train_rows),
        "held_out_rows": len(new_exam),
        "exams": {"role_novel": len(new_exam), "verify": len(verify_exam),
                  "abstain": len(abst_exam), "passages": len(passage_exam), "facts": len(fact_exam),
                  "construction": len(construct_exam), "paragraph": len(paragraph_exam),
                  "transformations": len(tf_exam), "word_classes": len(wc_exam),
                  "roles": len(role_exam), "greetings": len(greeting_exam),
                  "cue_free": len(cuefree_dev),
                  **{name: len(rows) for name, rows in prior_exams.items()}},
        "threshold": args.threshold, "require_termination": 1.0,
        "optimizer": {"kind": "fresh AdamW on continuation", "learning_rate": args.learning_rate,
                      "steps": args.steps},
        "retention_policy": {"max_loss_increase": 0.40},
        "note": "candidate must NOT be resumed with the canonical answer_windows; label encoding is script-local only",
    }
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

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
    held_ids = {r["id"] for r in new_exam}
    kept_held = [r for r in records if r["id"] in held_ids]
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
        development_ids=tuple(r["id"] for r in kept_held),
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=3600.0,
    )

    original = train_mod.answer_windows
    train_mod.answer_windows = make_byte_wrapper(byte_ids_by_doc)
    try:
        report = train(records, ByteBPE.load(TOKENIZER), out, opts, _continuation=origin)
    finally:
        train_mod.answer_windows = original
    print(f"training done at step {report['step']}; running exams", flush=True)
    state = load(report["checkpoint"])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)
    scores = {
        "role_novel": exam(model, tokenizer, kept_held, max_new_tokens=40),
        "verify": exam(model, tokenizer, verify_exam, max_new_tokens=20),
        "abstain": exam(model, tokenizer, abst_exam, max_new_tokens=40),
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
              "byte_encoded_rows": len(byte_ids_by_doc),
              "exams": {n: {"n": s["n"], "accuracy": s["exact_accuracy"],
                            "termination": s["termination_rate"]} for n, s in scores.items()},
              "retention_delta": round(after["letters"]["loss"] - before["letters"]["loss"], 3),
              "weights": state["weights_sha256"], "checkpoint": str(report["checkpoint"]),
              "step": report["step"]}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def make_twofact(seed: int, n: int) -> list[tuple]:
    rng = random.Random(seed)
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    items = []
    while len(items) < n:
        s1, s2 = rng.sample(vocab, 2)
        p1, p2 = rng.sample(PURPOSES, 2)
        f1, f2 = rng.randrange(len(FORMS)), rng.randrange(len(FORMS))
        if f1 == f2:
            continue
        items.append((s1, p1, f1, s2, p2, f2, rng.choice((1, 2)),
                      "yes" if rng.random() < 0.5 else "no"))
    return items


if __name__ == "__main__":
    main()
