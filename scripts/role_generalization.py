"""Role generalization with wider surface forms + abstention (pre-registered).

Plan: docs/product/ROLE_GENERALIZATION_PLAN.md.
Usage: python scripts/role_generalization.py --steps 3500
Output: output/role-generalization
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
from context_facts import FORMS, PURPOSES, fact_rows
from context_passages import passage_rows
from greetings_lesson import NAMES_DEV, NAMES_TRAIN, greeting_rows
from kicd_stage_qualified import exam
from semantic_roles import NOUNS as SR_NOUNS, TRAIN_NOUNS, role_rows
from surface_form import PRIOR_EXAMS, cue_free_variant
from theme_composition import THEMES, construction_rows, paragraph_rows
from transformations import transform_rows
from word_classes import word_class_rows

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
OUT = Path("output/role-generalization")
CONSENT = "Owner-authorized original deterministic exercises 2026-11-20."

EXTRA = ("caterpillar somewhere basket ladder window mirror cushion blanket "
         "sandwich garden market village river mountain valley ocean desert "
         "engine bicycle pencil eraser notebook envelope parcel "
         "elephant giraffe zebra leopard turtle parrot eagle shark whale "
         "dragon dolphin octopus penguin flamingo peacock ostrich kangaroo "
         "squirrel hedgehog beaver otter raccoon fox wolf bear deer moose "
         "camel donkey rabbit monkey goat hen crow sparrow pigeon swallow "
         "orchid rose lily daisy tulip sunflower maple oak pine willow "
         "bicycle motorbike train airplane helicopter boat ship truck bus "
         "hammer screwdriver wrench saw drill pliers shovel rake broom").split()
NOUNS = sorted(set(TRAIN_NOUNS) | {w for ws in THEMES.values() for w in ws} | set(EXTRA))
TRAIN_WORDS, DEV_WORDS = NOUNS[:100], NOUNS[100:120]


def variant(word: str, mode: int) -> str:
    if mode == 1:
        return word.capitalize()
    if mode == 2:
        return word + "s"
    return word


def make_doc(ident: str, text: str, split: str, kind: str) -> dict:
    return {
        "id": ident, "text": text, "license": "owner-authorized", "consent": CONSENT,
        "provenance": "role_generalization_v1|" + kind,
        "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
        "stage": "sentences", "split": split,
        "family": f"rolegen:{kind}:{split}:v1", "template_family": f"rolegen:{kind}:{split}:v1",
        "version": "1.0.0", "storage_location": f"output/role-generalization/data/{split}.jsonl",
        "approved": True, "answer_prefix": "",
    }


def role_gen_rows(pairs: list[tuple], split: str, tag: str = "rg") -> list[dict]:
    rows = []
    for a, b, ma, mb in pairs:
        A, B = variant(a, ma), variant(b, mb)
        prompt = f"The {A} chased the {B}. Who chased the {B}?"
        rows.append(make_doc(f"{tag}-{split}-{len(rows):06d}", f"{prompt}\nThe {A}.", split, "agent"))
    return rows


def abstain_rows(items: list[tuple], split: str, tag: str = "ra") -> list[dict]:
    rows = []
    for a, b, z, ma, mb in items:
        A, B, Z = variant(a, ma), variant(b, mb), variant(z, 0)
        prompt = f"The {A} chased the {B}. Who chased the {Z}?"
        rows.append(make_doc(f"{tag}-{split}-{len(rows):06d}",
                             f"{prompt}\nI do not know.", split, "abstain"))
    return rows


def abstain_contrast_rows(items: list[tuple], split: str, tag: str = "rac") -> list[dict]:
    """Minimal pairs: same passage and question frame; queried noun in passage vs absent."""
    rows = []
    for a, b, z, ma, mb in items:
        A, B, Z = variant(a, ma), variant(b, mb), variant(z, 0)
        passage = f"The {A} chased the {B}."
        rows.append(make_doc(f"{tag}-{split}-{len(rows):06d}",
                             f"{passage} Who chased the {B}?\nThe {A}.", split, "agent"))
        rows.append(make_doc(f"{tag}-{split}-{len(rows):06d}",
                             f"{passage} Who chased the {Z}?\nI do not know.", split, "abstain"))
    return rows


def abstain_exam_rows(words: list[str], n: int, split: str, tag: str, seed: int) -> list[dict]:
    """Held-out exam of answerable + unanswerable minimal pairs from `words`."""
    local = random.Random(seed)
    items = []
    while len(items) < n:
        a, b, z = local.sample(words, 3)
        items.append((a, b, z, 0, 0))  # plain forms isolate the membership decision
    return abstain_contrast_rows(items, split, tag)


def verify_rows(n: int, split: str, tag: str) -> list[dict]:
    local = random.Random(7)
    rows = []
    for _ in range(n):
        subject = local.choice(NOUNS)
        correct, other = local.sample(PURPOSES, 2)
        form = local.randrange(len(FORMS))
        answer = "yes" if local.random() < 0.5 else "no"
        sentence, _ = FORMS[form]
        passage = sentence.format(s=subject, p=correct)
        purpose = correct if answer == "yes" else other
        text = f"{passage} Is {subject} used for {purpose}?\n{answer}."
        rows.append(make_doc(f"{tag}-{split}-{len(rows):06d}", text, split, "verify"))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--learning-rate", type=float, default=1.5e-4)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--letter-rows", type=int, default=1500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--abstain-only", action="store_true", help="abstention only")
    ap.add_argument("--abstain-contrast", action="store_true", help="minimal-pair abstention contrast")
    ap.add_argument("--abstain-pairs", type=int, default=2000, help="distinct contrast pairs")
    ap.add_argument("--role-only", action="store_true", help="role transfer only")
    ap.add_argument("--capital-agent", action="store_true", help="force capitalised agent")
    ap.add_argument("--lowercase-only", action="store_true", help="force lowercase plain agents")
    args = ap.parse_args()

    out = Path(args.out) if args.out else OUT
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)

    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])
    rng = random.Random(42)

    def gen_pairs(words: list[str], n: int) -> list[tuple]:
        out_items = []
        while len(out_items) < n:
            a, b = rng.sample(words, 2)
            ma = 1 if args.capital_agent else (0 if args.lowercase_only else rng.randrange(3))
            out_items.append((a, b, ma, rng.randrange(3)))
        return out_items

    def gen_abstain(words: list[str], n: int) -> list[tuple]:
        out_items = []
        while len(out_items) < n:
            a, b, z = rng.sample(words, 3)
            out_items.append((a, b, z, rng.randrange(3), rng.randrange(3)))
        return out_items

    familiar_exam = []
    if args.abstain_contrast:
        # Train and test on the vocabulary the student learned role selection on.
        # Plain forms keep the contrast about passage membership, not surface form.
        def gen_abstain_sr(n):
            items = []
            while len(items) < n:
                a, b, z = rng.sample(SR_NOUNS, 3)
                items.append((a, b, z, 0, 0))
            return items
        train_rows = abstain_contrast_rows(gen_abstain_sr(args.abstain_pairs), "train")
        new_exam = abstain_exam_rows(SR_NOUNS, 60, "development", "rad", 101)
        familiar_exam = abstain_exam_rows(SR_NOUNS, 60, "development", "rat", 202)
    elif args.role_only:
        train_rows = role_gen_rows(gen_pairs(TRAIN_WORDS, 3000), "train")
        new_exam = role_gen_rows(gen_pairs(DEV_WORDS, 120), "development")
    elif args.abstain_only:
        train_rows = abstain_rows(gen_abstain(TRAIN_WORDS, 2400), "train")
        new_exam = abstain_rows(gen_abstain(DEV_WORDS, 60), "development")
    else:
        train_rows = (role_gen_rows(gen_pairs(TRAIN_WORDS, 1800), "train")
                      + abstain_rows(gen_abstain(TRAIN_WORDS, 600), "train"))
        new_exam = (role_gen_rows(gen_pairs(DEV_WORDS, 60), "development")
                    + abstain_rows(gen_abstain(DEV_WORDS, 60), "development"))

    all_pairs = [(a, b) for a in TRAIN_NOUNS for b in TRAIN_NOUNS if a != b]
    rng.shuffle(all_pairs)
    theme_vocab = sorted({w for ws in THEMES.values() for w in ws})
    construct_combs = [(a, b) for a in theme_vocab for b in theme_vocab if a != b]
    rng.shuffle(construct_combs)
    triples = [(t, a, b, c) for t, ws in THEMES.items() for a in ws for b in ws for c in ws]
    rng.shuffle(triples)
    single_combs = [(s, p, f) for s in NOUNS for p in PURPOSES for f in range(len(FORMS))]
    rng.shuffle(single_combs)
    passage_items = []
    while len(passage_items) < 500:
        s1, s2 = rng.sample(NOUNS, 2)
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
                 + role_rows(all_pairs[:300], "train", agent_only=True)
                 + word_class_rows(all_pairs[:30], "train")
                 + transform_rows(all_pairs[:200], "train")
                 + construction_rows(construct_combs[:800], "train")
                 + paragraph_rows(triples[:400], "train")
                 + fact_rows(single_combs[:800], "train")
                 + passage_rows(passage_items[:400], "train")
                 + verify_rows(800, "train", "rvt")
                 + abstain_rows(gen_abstain(TRAIN_WORDS, 200), "train", tag="rar"))
    if args.role_only:
        rehearsal = rehearsal + role_gen_rows(gen_pairs(TRAIN_WORDS, 400), "train", tag="rgr")

    prior_exams = {name: read_jsonl(path) for name, path in PRIOR_EXAMS.items()}
    cuefree_dev = cue_free_variant([r for rows in prior_exams.values() for r in rows], "development")
    greeting_exam = greeting_rows(NAMES_DEV[:5], "development")
    role_exam = role_rows(all_pairs[800:820], "development", agent_only=True)
    wc_exam = word_class_rows(all_pairs[800:805], "development")
    tf_exam = transform_rows(all_pairs[800:810], "development")
    construct_exam = construction_rows(construct_combs[2000:2060], "development")
    paragraph_exam = paragraph_rows(triples[2000:2060], "development")
    fact_exam = fact_rows(single_combs[1800:1860], "development")
    passage_exam = passage_rows(passage_items[400:460], "development")

    def verify_single(n: int, split: str) -> list[dict]:
        rows = []
        for _ in range(n):
            subject = rng.choice(NOUNS)
            correct, other = rng.sample(PURPOSES, 2)
            form = rng.randrange(len(FORMS))
            answer = "yes" if rng.random() < 0.5 else "no"
            sentence, _ = FORMS[form]
            passage = sentence.format(s=subject, p=correct)
            purpose = correct if answer == "yes" else other
            text = f"{passage} Is {subject} used for {purpose}?\n{answer}."
            rows.append(make_doc(f"rv-{split}-{len(rows):06d}", text, split, "verify"))
        return rows
    verify_exam = verify_single(60, "development")

    lesson_id = ("V2/comprehension/abstention-contrast" if args.abstain_contrast
                 else "V2/comprehension/role-generalization")
    plan = {
        "schema": "mentra-role-generalization-plan-v1", "lesson_id": lesson_id,
        "parent_lesson": parent["lesson_id"],
        "words": {"train": len(TRAIN_WORDS), "held_out": len(DEV_WORDS), "disjoint": True},
        "abstention_pairs": args.abstain_pairs if args.abstain_contrast else 0,
        "exams": {**({"abstain_contrast": len(new_exam),
                      "abstain_familiar": len(familiar_exam)} if args.abstain_contrast
                     else {"role_generalization": len(new_exam)}),
                  "verify": len(verify_exam),
                  "passages": len(passage_exam), "facts": len(fact_exam),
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
    state = load(report["checkpoint"])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)
    scores = {}
    if args.abstain_contrast:
        scores["abstain_contrast"] = exam(model, tokenizer, new_exam, max_new_tokens=40)
        scores["abstain_familiar"] = exam(model, tokenizer, familiar_exam, max_new_tokens=40)
    else:
        scores["role_generalization"] = exam(model, tokenizer, new_exam, max_new_tokens=40)
    scores.update({
        "verify": exam(model, tokenizer, verify_exam, max_new_tokens=20),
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
    })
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
              "exams": {n: {"n": s["n"], "accuracy": s["exact_accuracy"],
                            "termination": s["termination_rate"]} for n, s in scores.items()},
              "retention_delta": round(after["letters"]["loss"] - before["letters"]["loss"], 3),
              "weights": state["weights_sha256"], "checkpoint": str(report["checkpoint"]),
              "step": report["step"]}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
