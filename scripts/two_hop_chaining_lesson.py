"""Curriculum lesson: two-hop relational chaining from the accepted category-relation student.

Teaches transitive chains (A young B; B is C => A is C) with balanced minimal pairs,
same-family hard negatives, cover-balanced templates, frozen exam, full rehearsal + 3000
abstain rows. Pre-registered in research/TWO_HOP_LESSON_V1_PLAN.md.

Usage:
    python scripts/two_hop_chaining_lesson.py --steps 2800 --seed 27182 \
        --parent-checkpoint output/category-relation-v3/seed-16180/step-00002800.pt \
        --out-base output/two-hop-v1 --no-ledger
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
from mentra.artifacts.checkpoints import file_sha256
from mentra.curriculum.planner import accepted
from mentra.data.documents import select, windows
from mentra.evaluation.language import next_token_metrics
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from consolidate_lessons import EARLY_TRAIN_SETS, load_prior_records, read_jsonl
from context_facts import FORMS as CF_FORMS, PURPOSES, fact_rows
from context_passages import passage_rows
from greetings_lesson import NAMES_TRAIN, greeting_rows
from semantic_roles import NOUNS as SR_NOUNS, role_rows
from surface_form import PRIOR_EXAMS, cue_free_variant
from theme_composition import THEMES, construction_rows, paragraph_rows
from transformations import transform_rows
from word_classes import word_class_rows

import role_generalization as rg
import negative_facts as nf
from category_relation_lesson import (
    make_doc, detailed_exam, make_patient_rows, make_twofact_items,
    build_category_rows, TRAIN_NONCE, DEV_NONCE, SEALED_NONCE,
    CATEGORIES, PARENTS, PARENT_CATEGORY_MAP, SUPERFAMILY, EXAM_SEED,
)

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
ACCEPTED_WEIGHTS = "5093732c0d0783260f3385c3cd0cd43bce25626c3fa1a40c785b418705cab72e"

# 3 cover-balanced trained chain phrasings; 2 held-out (unseen). Question is constant, so the
# held-out exam specifically tests extracting the chain from unseen passage phrasings.
TRAIN_CHAIN_FORMS = [
    "{a} is a young {b}. The {b} is a {c}.",
    "{a} is a young {b}. {b}s are {c}s.",
    "{a} is a young {b}. The {b} belongs to the {c} group.",
]
HELD_CHAIN_FORMS = [
    "{a} is a young {b}. The {b} is classified as a {c}.",
    "{a} is a young {b}. The {b} is a type of {c}.",
]
QUESTION = "Is {a} a {q}?"


def build_chain_rows(entities: list[str], forms: list[str], split: str, seed: int, count: int) -> list[dict]:
    """Balanced minimal pairs: identical passage, yes on the true chain category C, no on a
    same-family distractor D. Cover-balanced across forms. Anchors = (entity, parent, form)."""
    rng = random.Random(seed)
    anchors = [(a, b, fi) for fi in range(len(forms)) for a in entities for b in PARENTS]
    rng.shuffle(anchors)
    rows, seen = [], set()
    for a, b, fi in anchors[:count]:
        stmt = forms[fi].format(a=a, b=b, c=PARENT_CATEGORY_MAP[b])
        c = PARENT_CATEGORY_MAP[b]
        same_family = [x for x in CATEGORIES if x != c and SUPERFAMILY[x] == SUPERFAMILY[c]]
        d = rng.choice(same_family) if same_family else rng.choice([x for x in CATEGORIES if x != c])
        for ans, q in (("yes", c), ("no", d)):
            text = f"{stmt} {QUESTION.format(a=a, q=q)}\n{ans}."
            if text in seen:
                continue
            seen.add(text)
            rows.append(make_doc(f"th-{split}-{len(rows):06d}", text, split, f"twohop:{split}:v1"))
    return rows


def build_broken_rows(entities: list[str], split: str, seed: int, count: int) -> list[dict]:
    """Chain-tracking minimal pair: second fact about the SAME parent (yes) vs a DIFFERENT
    parent (no). Only the parent in the second fact changes; answer must follow the chain."""
    rng = random.Random(seed)
    rows, seen = [], set()
    # Unique (a, b) anchors, each yielding exactly one yes (2nd fact about b) + one no
    # (2nd fact about a different-parent d). Random sampling collapsed yes rows via dedup.
    anchors = [(a, b) for a in entities for b in PARENTS]
    rng.shuffle(anchors)
    for a, b in anchors[:count]:
        diff = [d for d in PARENTS if d != b and PARENT_CATEGORY_MAP[d] != PARENT_CATEGORY_MAP[b]]
        if not diff:
            continue
        d = rng.choice(diff)
        for ans, second_parent in (("yes", b), ("no", d)):
            c = PARENT_CATEGORY_MAP[second_parent]
            passage = f"{a} is a young {b}. The {second_parent} is a {c}."
            text = f"{passage} {QUESTION.format(a=a, q=c)}\n{ans}."
            if text in seen:
                continue
            seen.add(text)
            rows.append(make_doc(f"bk-{split}-{len(rows):06d}", text, split, f"broken:{split}:v1"))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--learning-rate", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=27182)
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parent-checkpoint", required=True)
    ap.add_argument("--out-base", required=True)
    args = ap.parse_args()

    out = Path(args.out_base) / ("smoke" if args.smoke else f"seed-{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    steps = 100 if args.smoke else args.steps

    parent = accepted(LEDGER)
    est = load(Path(args.parent_checkpoint))
    if est["weights_sha256"] != ACCEPTED_WEIGHTS:
        raise SystemExit("parent checkpoint is not the canonical accepted 5093732c… student")
    if parent["weights_sha256"] != ACCEPTED_WEIGHTS:
        raise SystemExit("ledger accepted student is not 5093732c…")
    pstate = est
    print(f"Parent: {parent['lesson_id']} | {parent['weights_sha256'][:16]}", flush=True)

    # New-skill data: chain minimal pairs. Frozen exams use EXAM_SEED for all training seeds.
    train_chain = build_chain_rows(TRAIN_NONCE, TRAIN_CHAIN_FORMS, "train", args.seed, count=4000)
    sealed_chain = build_chain_rows(SEALED_NONCE, TRAIN_CHAIN_FORMS, "sealed", EXAM_SEED, count=120)
    held_chain = build_chain_rows(SEALED_NONCE, HELD_CHAIN_FORMS, "held_tpl", EXAM_SEED, count=80)
    broken_exam = build_broken_rows(SEALED_NONCE, "broken", EXAM_SEED, count=60)
    # Broken-chain TRAINING pairs: teach that the second fact must be about the SAME parent.
    # Without these, sealed is passable by a lexical shortcut (queried category mentioned), but
    # broken-chain stays at chance — the smoke test exposed exactly this (sealed 0.95, broken 0.565).
    train_broken = build_broken_rows(TRAIN_NONCE, "train", args.seed, count=2000)

    # Retention exams (prior skills, incl. the just-learned category relation)
    tok = ByteBPE.load(TOKENIZER)
    cat_exam = build_category_rows(SEALED_NONCE, __import__('category_relation_lesson').TRAIN_FORMS,
                                   "development", EXAM_SEED, count=80)
    all_pairs = [(a, b) for a in SR_NOUNS for b in SR_NOUNS if a != b]
    random.Random(606).shuffle(all_pairs)
    patient_exam = make_patient_rows([random.Random(606).sample(SR_NOUNS, 2) for _ in range(60)], "development")
    abstain_exam = rg.abstain_exam_rows(SR_NOUNS, 60, "development", "th_uae", 707)
    twofact_exam = nf.build_mirrored(make_twofact_items(EXAM_SEED + 9, 60), "development")
    agent_exam = role_rows(all_pairs[800:830], "development", agent_only=True)
    fact_exam = fact_rows([(s, p, f) for s in sorted({w for ws in THEMES.values() for w in ws})
                           for p in PURPOSES for f in range(len(CF_FORMS))][1800:1860], "development")

    # Rehearsal: full prior-skill mix + category retention + 3000 abstain rows (the v3 fix).
    rng = random.Random(args.seed)
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    cued_train = [r for p in PRIOR_EXAMS.values() for r in read_jsonl(p.parent / "train.jsonl")]
    early = []
    for p in EARLY_TRAIN_SETS:
        s = read_jsonl(p); rng.shuffle(s); early.extend(s[:1500 // len(EARLY_TRAIN_SETS)])
    construct_combs = [(a, b) for a in vocab for b in vocab if a != b]; rng.shuffle(construct_combs)
    triples = [(t, a, b, c) for t, ws in THEMES.items() for a in ws for b in ws for c in ws]; rng.shuffle(triples)
    single_combs = [(s, p, f) for s in vocab for p in PURPOSES for f in range(len(CF_FORMS))]; rng.shuffle(single_combs)
    abst_items = []
    arng = random.Random(args.seed + 11)
    while len(abst_items) < 1500:
        a, b, z = arng.sample(SR_NOUNS, 3); abst_items.append((a, b, z, 0, 0))
    cat_rehearsal = build_category_rows(TRAIN_NONCE, __import__('category_relation_lesson').TRAIN_FORMS,
                                        "train", args.seed, count=1500)
    rehearsal = (cued_train + cue_free_variant(cued_train, "train") + early
                 + greeting_rows(NAMES_TRAIN, "train") + role_rows(all_pairs[:300], "train")
                 + word_class_rows(all_pairs[:20], "train") + transform_rows(all_pairs[:200], "train")
                 + construction_rows(construct_combs[:400], "train") + paragraph_rows(triples[:400], "train")
                 + fact_rows(single_combs[:500], "train")
                 + nf.build_contrast(make_twofact_items(args.seed + 10, 2000), "train")
                 + rg.abstain_contrast_rows(abst_items, "train", "th_uac")
                 + cat_rehearsal)

    retention_rows = load_prior_records(pstate)
    retention_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))
    # Only train/development rows go into `records` (validate_documents enforces split values).
    # Sealed/held/broken exams are scoring-only and never enter the training pool.
    records, seen_ids, seen_text = [], set(), set()
    for r in retention_rows + rehearsal + train_chain + train_broken + cat_exam:
        key = " ".join(r["text"].casefold().split())
        if r["id"] in seen_ids or key in seen_text:
            continue
        seen_ids.add(r["id"]); seen_text.add(key); records.append(r)
    training_ids = tuple(r["id"] for r in rehearsal + train_chain + train_broken if r["id"] in seen_ids)
    dev_ids = tuple(r["id"] for r in cat_exam if r["id"] in seen_ids)

    origin = {**pstate, "replay_ids": (), "retention_ids": tuple(i for i in retention_ids if i in seen_ids),
              "parent": {"sha256": parent["checkpoint_sha256"], "weights_sha256": parent["weights_sha256"],
                         "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}
    opts = LanguageOptions(total_steps=steps, sequence_length=64, batch_size=8,
                           learning_rate=args.learning_rate, eval_every=max(250, steps // 5),
                           profile="foundation", stages=("letters", "sentences"),
                           lesson_id="V2/comprehension/two-hop-chaining", training_ids=training_ids,
                           development_ids=dev_ids, answer_masked=True,
                           allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0)

    t0 = time.time()
    report = train(records, tok, out, opts, _continuation=origin)
    wall = round(time.time() - t0, 2)
    state = load(report["checkpoint"])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)

    scores = {
        "sealed_chain": detailed_exam(model, tokenizer, sealed_chain),
        "held_chain": detailed_exam(model, tokenizer, held_chain),
        "broken_chain": detailed_exam(model, tokenizer, broken_exam),
        "category": detailed_exam(model, tokenizer, cat_exam),
        "agent": detailed_exam(model, tokenizer, agent_exam),
        "patient": detailed_exam(model, tokenizer, patient_exam),
        "twofact": detailed_exam(model, tokenizer, twofact_exam),
        "abstain": detailed_exam(model, tokenizer, abstain_exam),
        "facts": detailed_exam(model, tokenizer, fact_exam),
    }
    prior_win = windows(retention_rows, tok, 64, split="development")
    before = next_token_metrics(restore_model(load(Path(parent['checkpoint']))), prior_win)['loss']
    after = next_token_metrics(model, prior_win)['loss']

    # FIXED gates from the plan (not weaker)
    sc, hc, bk = scores['sealed_chain'], scores['held_chain'], scores['broken_chain']
    checks = {
        'sealed_exact>=0.95': sc['exact_accuracy'] >= 0.95,
        'sealed_yes>=0.95': sc['yes_recall'] >= 0.95,
        'sealed_no>=0.95': sc['no_recall'] >= 0.95,
        'held>=0.90': hc['exact_accuracy'] >= 0.90,
        'broken>=0.90': bk['exact_accuracy'] >= 0.90,
        'termination': all(v['termination_rate'] >= 1.0 for v in scores.values()),
        **{f'ret_{k}>=0.95': scores[k]['exact_accuracy'] >= 0.95 for k in ['category','agent','patient','twofact','abstain','facts']},
        'letter<=0.40': (after - before) <= 0.40,
    }
    passed = all(checks.values())
    result = {'lesson_id': 'V2/comprehension/two-hop-chaining', 'seed': args.seed, 'steps': steps,
              'wall_time_sec': wall, 'passed': passed, 'failed_gates': [k for k, v in checks.items() if not v],
              'scores': {k: {'n': v['n'], 'acc': v['exact_accuracy'], 'yes_rec': v['yes_recall'],
                             'no_rec': v['no_recall'], 'term': v['termination_rate']} for k, v in scores.items()},
              'letter_loss_before': before, 'letter_loss_after': after,
              'weights': state['weights_sha256'], 'checkpoint': str(report['checkpoint'])}
    (out / 'eval_results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f"Status: {'PASSED' if passed else 'FAILED'} | failed={result['failed_gates']} | "
          f"sealed={sc['exact_accuracy']} yes={sc['yes_recall']} no={sc['no_recall']} | "
          f"held={hc['exact_accuracy']} broken={bk['exact_accuracy']} | abstain={scores['abstain']['exact_accuracy']}", flush=True)


if __name__ == '__main__':
    main()
