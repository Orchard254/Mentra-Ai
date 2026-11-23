"""Curriculum lesson: Category Relations and Relational Reasoning.

Teaches category membership ('is a', 'is a young', group membership)
with disjoint nonce entities and varied templates, while preserving
all prior capabilities via comprehensive rehearsal.
Evaluates both one-hop category verification and two-hop relational chaining.

Pre-registered in research/CATEGORY_RELATION_PLAN.md.
Usage:
    python scripts/category_relation_lesson.py --steps 3000 --seed 31415
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import torch

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.curriculum.planner import RetentionPolicy, accepted, ledger_lock, record_decision
from mentra.data.documents import select, windows
from mentra.evaluation.language import next_token_metrics
from mentra.inference.language import sample
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from consolidate_lessons import EARLY_TRAIN_SETS, load_prior_records, read_jsonl
from context_facts import FORMS as CF_FORMS, PURPOSES, fact_rows
from context_passages import passage_rows
from greetings_lesson import NAMES_DEV, NAMES_TRAIN, greeting_rows
from kicd_stage_qualified import exam
from semantic_roles import NOUNS as SR_NOUNS, role_rows
from surface_form import PRIOR_EXAMS, cue_free_variant
from theme_composition import THEMES, construction_rows, paragraph_rows
from transformations import transform_rows
from word_classes import word_class_rows

import role_generalization as rg
import negative_facts as nf

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
OUT_BASE = Path("output/category-relation")
CONSENT = "Owner-authorized original deterministic exercises 2026-11-23."

CATEGORIES = [
    "mammal", "bird", "fish", "reptile", "insect", "amphibian",
    "tree", "flower", "fruit", "tool", "garment",
]

# Super-families enable SAME-family hard negatives (co-hyponyms), not arbitrary wrong categories.
SUPERFAMILY = {
    "mammal": "animal", "bird": "animal", "fish": "animal", "reptile": "animal",
    "insect": "animal", "amphibian": "animal",
    "tree": "plant", "flower": "plant", "fruit": "plant",
    "tool": "artifact", "garment": "artifact",
}

PARENTS = [
    "cow", "dog", "cat", "hen", "duck",
    "sheep", "goat", "horse", "frog", "lion",
]

PARENT_CATEGORY_MAP = {
    "cow": "mammal", "dog": "mammal", "cat": "mammal", "hen": "bird", "duck": "bird",
    "sheep": "mammal", "goat": "mammal", "horse": "mammal", "frog": "amphibian", "lion": "mammal",
}

TRAIN_NONCE = [
    "dap", "zog", "blem", "fip", "kru", "vop", "trel", "quim", "yorp", "plen",
    "gask", "snib", "vond", "crut", "wex", "chab", "prill", "thup", "glot", "drin",
    "morv", "spat", "jeb", "kex", "lond", "mep", "pux", "siv", "taz", "vorn",
]

DEV_NONCE = [
    "brin", "cleg", "dwap", "flim", "gren", "hox", "jisp", "kelt",
    "miv", "narv", "pelk", "rask", "sken", "torv", "wusp",
]

SEALED_NONCE = [
    "blik", "chom", "durn", "flet", "grib", "hulk", "jond", "klap", "murn", "nent",
    "pork", "quil", "rost", "skep", "tram", "vilt", "wern", "yolt", "zark", "glup",
]

PARENT_FAMILY = {p: SUPERFAMILY[c] for p, c in PARENT_CATEGORY_MAP.items()}

# 6 trained phrasings, used equally (cover-balanced) to avoid the skewed-frequency failure.
TRAIN_FORMS = [
    ("{s} is a {c}.", "Is {s} a {c}?"),
    ("{s} is a young {p}.", "Is {s} a young {p}?"),
    ("{s} belongs to the {c} group.", "Does {s} belong to the {c} group?"),
    ("{s} is one of the {c}.", "Is {s} one of the {c}?"),
    ("{s} is a member of the {c} group.", "Does {s} belong to the {c} group?"),
    ("{s} is an example of a {c}.", "Is {s} an example of a {c}?"),
]

# Fixed exam seed: ALL training seeds are scored on the SAME exam (no per-seed regeneration).
EXAM_SEED = 99001

HELD_OUT_FORMS = [
    ("{s} is classified as a {c}.", "Is {s} classified as a {c}?"),
    ("{s} is a type of {c}.", "Is {s} a type of {c}?"),
]


def make_doc(ident: str, text: str, split: str, family: str) -> dict:
    return {
        "id": ident, "text": text, "license": "owner-authorized", "consent": CONSENT,
        "provenance": "category_relations_v1", "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "language": "en", "stage": "sentences", "split": split,
        "family": family, "template_family": family,
        "version": "1.0.0", "storage_location": f"output/category-relation/data/{split}.jsonl",
        "approved": True, "answer_prefix": "",
    }


def build_category_rows(
    entities: list[str],
    forms: list[tuple[str, str]],
    split: str,
    seed: int,
    count: int,
) -> list[dict]:
    """Guaranteed minimal pairs: identical passage, question differs only in the queried
    attribute (c1 -> yes, same-family hard-negative c2 -> no). This breaks the lexical-slot
    shortcut that failed under unseen phrasing. Forms are used round-robin (cover-balanced).
    """
    rng = random.Random(seed)
    rows = []
    seen = set()
    # Enumerate UNIQUE anchors (entity, form, c1). Each anchor yields exactly one balanced
    # minimal pair (yes on c1, no on a same-family c2). Random draws + dedup underproduced yes
    # rows (36.8% yes in pre-flight); enumeration guarantees exact 50/50 and no dedup loss.
    anchors = []
    for fi, (stmt_t, q_t) in enumerate(forms):
        is_young = "{p}" in stmt_t
        pool = PARENTS if is_young else CATEGORIES
        fam_of = PARENT_FAMILY if is_young else SUPERFAMILY
        for ent in entities:
            for c1 in pool:
                anchors.append((ent, fi, c1, is_young, fam_of, pool))
    rng.shuffle(anchors)                              # cover-balanced across forms/entities
    for ent, fi, c1, is_young, fam_of, pool in anchors[:count]:
        stmt_t, q_t = forms[fi]
        stmt_kwargs = {"s": ent, "p": c1} if is_young else {"s": ent, "c": c1}
        stmt = stmt_t.format(**stmt_kwargs)
        same_family = [x for x in pool if x != c1 and fam_of[x] == fam_of[c1]]
        c2 = rng.choice(same_family) if same_family else rng.choice([x for x in pool if x != c1])
        for ans, qattr in (("yes", c1), ("no", c2)):
            q_kwargs = {"s": ent, "p": qattr} if is_young else {"s": ent, "c": qattr}
            text = f"{stmt} {q_t.format(**q_kwargs)}\n{ans}."
            if text in seen:
                continue
            seen.add(text)
            ident = f"cr-{split}-{len(rows):06d}"
            rows.append(make_doc(ident, text, split, f"category:{split}:v1"))
    return rows


def build_twohop_rows(
    entities: list[str],
    split: str,
    seed: int,
    count: int = 120,
) -> list[dict]:
    """Generates two-hop relational reasoning items:
    Passage: A is a young B. B is a C.
    Question: Is A a C? -> yes.
    Distractor: Is A a D? -> no.
    """
    rng = random.Random(seed)
    rows = []
    seen = set()
    for i in range(count):
        ent = rng.choice(entities)
        parent = rng.choice(PARENTS)
        cat = PARENT_CATEGORY_MAP[parent]
        other_cats = [c for c in CATEGORIES if c != cat]
        distractor_cat = rng.choice(other_cats)

        ans = "yes" if rng.random() < 0.5 else "no"
        target_cat = cat if ans == "yes" else distractor_cat

        passage = f"{ent} is a young {parent}. The {parent} is a {cat}."
        q = f"Is {ent} a {target_cat}?"
        text = f"{passage} {q}\n{ans}."
        if text in seen:
            continue
        seen.add(text)
        ident = f"th-{split}-{len(rows):06d}"
        rows.append(make_doc(ident, text, split, f"twohop:{split}:v1"))
    return rows


def detailed_exam(model: Any, tok: Any, rows: list[dict], max_new_tokens: int = 10) -> dict[str, Any]:
    """Scores exact accuracy and separate per-class yes/no recall."""
    was = model.training
    model.eval()
    hits, term = 0, 0
    yes_true, yes_pred = 0, 0
    no_true, no_pred = 0, 0
    samples = []
    try:
        with torch.no_grad():
            for r in rows:
                lines = r["text"].splitlines()
                prompt = "\n".join(lines[:-1]) + "\n"
                expected = lines[-1].strip()
                is_yes = expected == "yes."

                if is_yes:
                    yes_true += 1
                else:
                    no_true += 1

                out = sample(model, tok, prompt, max_new_tokens=max_new_tokens, greedy=True)
                ids = list(out["token_ids"])
                if 2 in ids:
                    ids = ids[: ids.index(2)]
                got = tok.decode(ids, errors="replace").strip()
                hit = (got == expected)
                hits += int(hit)
                term += int(out["terminated"])

                if is_yes and hit:
                    yes_pred += 1
                elif not is_yes and hit:
                    no_pred += 1

                if len(samples) < 6:
                    samples.append({"expected": expected, "got": got, "hit": hit})
    finally:
        model.train(was)

    n = max(1, len(rows))
    return {
        "n": len(rows),
        "hits": hits,
        "exact_accuracy": round(hits / n, 4),
        "termination_rate": round(term / n, 4),
        "yes_recall": round(yes_pred / max(1, yes_true), 4),
        "no_recall": round(no_pred / max(1, no_true), 4),
        "samples": samples,
    }


def make_patient_rows(pairs: list[tuple[str, str]], split: str) -> list[dict]:
    rows = []
    for a, b in pairs:
        text = f"The {a} chased the {b}. Who did the {a} chase?\nThe {b}."
        rows.append(make_doc(f"pt-{split}-{len(rows):06d}", text, split, f"patient:{split}:v1"))
    return rows


def make_twofact_items(seed: int, n: int) -> list[tuple]:
    rng = random.Random(seed)
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    items = []
    while len(items) < n:
        s1, s2 = rng.sample(vocab, 2)
        p1, p2 = rng.sample(PURPOSES, 2)
        f1, f2 = rng.randrange(len(CF_FORMS)), rng.randrange(len(CF_FORMS))
        if f1 == f2:
            continue
        tgt = rng.choice((1, 2))
        ans = "yes" if rng.random() < 0.5 else "no"
        items.append((s1, p1, f1, s2, p2, f2, tgt, ans))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--learning-rate", type=float, default=1.5e-4)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=31415)
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="Quick smoke test with 100 steps")
    ap.add_argument("--parent-checkpoint", default=None,
                    help="Explicit parent .pt for seed-robustness reruns; must match the canonically "
                         "accepted parent weights. With --no-ledger this never touches the ledger.")
    ap.add_argument("--out-base", default=str(OUT_BASE),
                    help="Output root; v2 rebuilds use a fresh dir so v1 evidence is preserved.")
    args = ap.parse_args()

    out_base = Path(args.out_base)
    steps = 100 if args.smoke else args.steps
    out = out_base / f"seed-{args.seed}" if not args.smoke else out_base / "smoke"
    out.mkdir(parents=True, exist_ok=True)

    parent = accepted(LEDGER)
    if args.parent_checkpoint:
        # Seed-robustness reruns must continue from the SAME original parent, not from a
        # previously promoted child. Build a parent record from the explicit checkpoint.
        from mentra.artifacts.checkpoints import file_sha256
        ep = Path(args.parent_checkpoint)
        est = load(ep)
        parent = {**parent,
                  "checkpoint": str(ep.resolve()),
                  "checkpoint_sha256": file_sha256(ep),
                  "weights_sha256": est["weights_sha256"],
                  "lesson_id": est["lesson_id"]}
        if est["weights_sha256"] != "98cec6c31fe89d9c102e4cbf1cb6326282e751e524c0d107355dc3ab4f8f9ff5":
            raise SystemExit("explicit parent is not the canonical 98cec6c3… parent")
        print(f"EXPLICIT PARENT (rerun): {parent['lesson_id']} | {parent['weights_sha256'][:16]}")
    pstate = load(Path(parent["checkpoint"]))
    print(f"Parent checkpoint: {parent['checkpoint']}")
    print(f"Parent lesson: {parent['lesson_id']} | weights SHA: {parent['weights_sha256'][:16]}")

    rng = random.Random(args.seed)

    # 1. Category relation training rows. count is now PAIRS (each emits yes+no), so 4000 pairs
    # = ~8000 rows, matching the scale of accepted paired lessons. Exams use a FIXED seed so all
    # training seeds are scored on identical items (no per-seed exam regeneration).
    train_cat_rows = build_category_rows(TRAIN_NONCE, TRAIN_FORMS, "train", args.seed, count=4000)
    dev_cat_rows = build_category_rows(DEV_NONCE, TRAIN_FORMS, "development", EXAM_SEED, count=100)
    sealed_cat_rows = build_category_rows(SEALED_NONCE, TRAIN_FORMS, "sealed", EXAM_SEED, count=120)
    held_template_rows = build_category_rows(SEALED_NONCE, HELD_OUT_FORMS, "held_tpl", EXAM_SEED, count=80)
    twohop_exam_rows = build_twohop_rows(SEALED_NONCE, "sealed_twohop", EXAM_SEED, count=120)

    # 2. Rehearsal generation (matching the accepted student's full capability battery)
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    all_pairs = [(a, b) for a in SR_NOUNS for b in SR_NOUNS if a != b]
    rng.shuffle(all_pairs)
    construct_combs = [(a, b) for a in vocab for b in vocab if a != b]
    rng.shuffle(construct_combs)
    triples = [(t, a, b, c) for t, ws in THEMES.items() for a in ws for b in ws for c in ws]
    rng.shuffle(triples)
    single_combs = [(s, p, f) for s in vocab for p in PURPOSES for f in range(len(CF_FORMS))]
    rng.shuffle(single_combs)

    passage_items = []
    while len(passage_items) < 400:
        s1, s2 = rng.sample(vocab, 2)
        f1, f2 = rng.randrange(len(CF_FORMS)), rng.randrange(len(CF_FORMS))
        if f1 == f2:
            continue
        passage_items.append((s1, rng.choice(PURPOSES), f1, s2, rng.choice(PURPOSES), f2, rng.choice((1, 2))))

    cued_train = [r for path in PRIOR_EXAMS.values() for r in read_jsonl(path.parent / "train.jsonl")]
    early = []
    for path in EARLY_TRAIN_SETS:
        source = read_jsonl(path)
        rng.shuffle(source)
        early.extend(source[: 1500 // len(EARLY_TRAIN_SETS)])

    patient_train = make_patient_rows(all_pairs[:200], "train")
    twofact_train = nf.build_contrast(make_twofact_items(args.seed + 10, 2000), "train")
    for r in twofact_train:
        r["id"] = r["id"].replace("nc-train-", "ncr-train-")
    abst_items = []
    arng = random.Random(args.seed + 11)
    # Restore the accepted lesson's abstention volume (3000 rows, 1:1 contrast). v2 used 600,
    # which was ~5.4% of the pool and caused systematic over-answering on unanswerable items.
    while len(abst_items) < 1500:
        a, b, z = arng.sample(SR_NOUNS, 3)
        abst_items.append((a, b, z, 0, 0))
    abst_train = rg.abstain_contrast_rows(abst_items, "train", "cat_uac")

    rehearsal = (
        cued_train + cue_free_variant(cued_train, "train") + early
        + greeting_rows(NAMES_TRAIN, "train")
        + role_rows(all_pairs[:300], "train")
        + word_class_rows(all_pairs[:20], "train")
        + transform_rows(all_pairs[:200], "train")
        + construction_rows(construct_combs[:400], "train")
        + paragraph_rows(triples[:400], "train")
        + fact_rows(single_combs[:500], "train")
        + passage_rows(passage_items[:300], "train")
        + patient_train + twofact_train + abst_train
    )

    # 3. Retention Exams
    pepairs = [random.Random(606).sample(SR_NOUNS, 2) for _ in range(60)]
    patient_exam = make_patient_rows(pepairs, "development")
    abstain_exam = rg.abstain_exam_rows(SR_NOUNS, 60, "development", "cat_uae", 707)
    twofact_exam = nf.build_mirrored(make_twofact_items(args.seed + 99, 60), "development")
    agent_exam = role_rows(all_pairs[800:830], "development", agent_only=True)
    fact_exam = fact_rows(single_combs[1800:1860], "development")

    # Baseline pre-check on twohop before training
    tok_loaded = ByteBPE.load(TOKENIZER)
    pre_model = restore_model(pstate)
    print("Evaluating baseline before training...")
    pre_twohop = detailed_exam(pre_model, tok_loaded, twohop_exam_rows)
    pre_cat = detailed_exam(pre_model, tok_loaded, sealed_cat_rows)
    print(f"Pre-training two-hop chaining accuracy: {pre_twohop['exact_accuracy']} (hits: {pre_twohop['hits']}/{pre_twohop['n']})")
    print(f"Pre-training category relation accuracy: {pre_cat['exact_accuracy']} (hits: {pre_cat['hits']}/{pre_cat['n']})")
    del pre_model

    lesson_id = "V2/comprehension/category-relation"
    plan = {
        "schema": "mentra-category-relation-plan-v1",
        "lesson_id": lesson_id,
        "parent_lesson": parent["lesson_id"],
        "parent_weights_sha256": parent["weights_sha256"],
        "seed": args.seed,
        "threshold": args.threshold,
        "optimizer": {"kind": "AdamW on continuation", "learning_rate": args.learning_rate, "steps": steps},
        "retention_policy": {"max_loss_increase": 0.40},
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    # Combine records with deduplication
    retention_rows = load_prior_records(pstate)
    retention_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))
    records, seen_ids, seen_text = [], set(), set()
    all_data = retention_rows + rehearsal + train_cat_rows + dev_cat_rows
    for row_data in all_data:
        key = " ".join(row_data["text"].casefold().split())
        if row_data["id"] in seen_ids or key in seen_text:
            continue
        seen_ids.add(row_data["id"])
        seen_text.add(key)
        records.append(row_data)

    train_docs = select(records, "train", ("letters", "sentences"))
    training_ids = tuple(d["id"] for d in train_docs)
    dev_ids = tuple(r["id"] for r in dev_cat_rows if r["id"] in seen_ids)
    retention_ids = tuple(i for i in retention_ids if i in seen_ids)

    origin = {
        **pstate,
        "replay_ids": (),
        "retention_ids": retention_ids,
        "parent": {
            "sha256": parent["checkpoint_sha256"],
            "weights_sha256": parent["weights_sha256"],
            "lesson_id": parent["lesson_id"],
            "path": parent["checkpoint"],
        },
    }
    opts = LanguageOptions(
        total_steps=steps, sequence_length=64, batch_size=8,
        learning_rate=args.learning_rate, eval_every=50 if args.smoke else max(250, steps // 5),
        profile="foundation", stages=("letters", "sentences"),
        lesson_id=lesson_id, training_ids=training_ids,
        development_ids=dev_ids,
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=3600.0,
    )

    t0 = time.time()
    report = train(records, tok_loaded, out, opts, _continuation=origin)
    wall_sec = round(time.time() - t0, 2)
    print(f"Training completed in {wall_sec}s at step {report['step']}.", flush=True)

    state = load(report["checkpoint"])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)

    print("\n--- Running Sealed Exams ---")
    res_sealed_cat = detailed_exam(model, tokenizer, sealed_cat_rows)
    print(f"Category Sealed Nonce: Acc={res_sealed_cat['exact_accuracy']} YesRec={res_sealed_cat['yes_recall']} NoRec={res_sealed_cat['no_recall']}")

    res_held_tpl = detailed_exam(model, tokenizer, held_template_rows)
    print(f"Category Held Templates: Acc={res_held_tpl['exact_accuracy']} YesRec={res_held_tpl['yes_recall']} NoRec={res_held_tpl['no_recall']}")

    res_twohop = detailed_exam(model, tokenizer, twohop_exam_rows)
    print(f"Two-Hop Relational Chaining: Acc={res_twohop['exact_accuracy']} YesRec={res_twohop['yes_recall']} NoRec={res_twohop['no_recall']}")

    print("\n--- Running Retention Exams ---")
    res_agent = detailed_exam(model, tokenizer, agent_exam)
    res_patient = detailed_exam(model, tokenizer, patient_exam)
    res_twofact = detailed_exam(model, tokenizer, twofact_exam)
    res_abstain = detailed_exam(model, tokenizer, abstain_exam)
    res_facts = detailed_exam(model, tokenizer, fact_exam)

    print(f"Retention Agent: {res_agent['exact_accuracy']}")
    print(f"Retention Patient: {res_patient['exact_accuracy']}")
    print(f"Retention Two-Fact: {res_twofact['exact_accuracy']}")
    print(f"Retention Abstain: {res_abstain['exact_accuracy']}")
    print(f"Retention Facts: {res_facts['exact_accuracy']}")

    # Measure letter retention loss
    prior_win = windows(retention_rows, tok_loaded, 64, split="development")
    before = {"letters": next_token_metrics(restore_model(pstate), prior_win)}
    after = {"letters": next_token_metrics(restore_model(state), prior_win)}
    parent_loss = before["letters"]["loss"]
    child_loss = after["letters"]["loss"]
    loss_delta = round(child_loss - parent_loss, 4)
    print(f"Letter Retention: parent_loss={parent_loss:.4f}, child_loss={child_loss:.4f}, delta={loss_delta:+.4f} (limit <= +0.40)")

    # Fixed gates from CATEGORY_RELATION_V2_PLAN.md — NOT the weaker 0.90-recall version.
    passed_category = (
        res_sealed_cat["exact_accuracy"] >= 0.95
        and res_sealed_cat["yes_recall"] >= 0.95
        and res_sealed_cat["no_recall"] >= 0.95
        and res_held_tpl["exact_accuracy"] >= 0.90
        and res_sealed_cat["termination_rate"] >= 1.0
        and res_held_tpl["termination_rate"] >= 1.0
    )
    passed_retention = (
        res_agent["exact_accuracy"] >= 0.95
        and res_patient["exact_accuracy"] >= 0.95
        and res_twofact["exact_accuracy"] >= 0.95
        and res_abstain["exact_accuracy"] >= 0.95
        and res_facts["exact_accuracy"] >= 0.95
        and loss_delta <= 0.40
    )
    passed_overall = passed_category and passed_retention

    results_payload = {
        "lesson_id": lesson_id,
        "seed": args.seed,
        "steps": steps,
        "wall_time_sec": wall_sec,
        "passed_category": passed_category,
        "passed_retention": passed_retention,
        "passed_overall": passed_overall,
        "pre_training": {
            "category_acc": pre_cat["exact_accuracy"],
            "twohop_acc": pre_twohop["exact_accuracy"],
        },
        "post_training": {
            "sealed_category": res_sealed_cat,
            "held_templates": res_held_tpl,
            "twohop_chaining": res_twohop,
            "retention": {
                "agent": res_agent["exact_accuracy"],
                "patient": res_patient["exact_accuracy"],
                "twofact": res_twofact["exact_accuracy"],
                "abstain": res_abstain["exact_accuracy"],
                "facts": res_facts["exact_accuracy"],
                "parent_letter_loss": parent_loss,
                "child_letter_loss": child_loss,
                "loss_delta": loss_delta,
            },
        },
    }
    (out / "eval_results.json").write_text(json.dumps(results_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nResults written to {out / 'eval_results.json'}")

    if passed_overall and not args.no_ledger and not args.smoke:
        with ledger_lock(LEDGER) as directory:
            plan_bytes = (out / "plan.json").read_bytes()
            plan_sha = hashlib.sha256(plan_bytes).hexdigest()
            qualification = {
                "schema": "mentra-academy-qualification-v1",
                "passed": passed_overall,
                "reasons": [],
                "plan_sha256": plan_sha,
                "unseen_exams": {
                    "sealed_category": {
                        "exact_accuracy": res_sealed_cat["exact_accuracy"],
                        "termination_rate": res_sealed_cat["termination_rate"],
                    },
                    "twohop_chaining": {
                        "exact_accuracy": res_twohop["exact_accuracy"],
                        "termination_rate": res_twohop["termination_rate"],
                    },
                },
            }
            rec = record_decision(
                directory,
                report["checkpoint"],
                state,
                before=before,
                after=after,
                policy=RetentionPolicy(max_loss_increase=0.40),
                parent=parent,
                qualification=qualification,
            )
            print(f"PROMOTED to ledger: {rec['decision_sha256'][:16]}")
    else:
        status_msg = "PASSED" if passed_overall else "FAILED"
        print(f"Status: {status_msg} (ledger write: {not args.no_ledger and not args.smoke})")


if __name__ == "__main__":
    main()
