"""Curriculum lesson: three-hop / multi-fact integration from the accepted 2-hop student.

Chains: A young B; B is category C; C is in superfamily S => A is in S. Balanced minimal pairs,
hard negatives (different superfamily), broken-chain tracking, cover-balanced templates, frozen
exam, full rehearsal + 3000 abstain rows. Pre-registered in research/THREE_HOP_LESSON_V1_PLAN.md.

Usage:
    python scripts/three_hop_lesson.py --steps 2800 --seed 27182 \
        --parent-checkpoint output/two-hop-v1/seed-43219/step-00002800.pt \
        --out-base output/three-hop-v1 --no-ledger
"""
from __future__ import annotations

import argparse, json, random, time, sys
from pathlib import Path
from typing import Any

import torch

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.artifacts.checkpoints import file_sha256
from mentra.curriculum.planner import accepted
from mentra.data.documents import windows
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
    TRAIN_FORMS as CAT_TRAIN_FORMS, PARENT_CATEGORY_MAP, SUPERFAMILY, EXAM_SEED,
)
from two_hop_chaining_lesson import (
    build_chain_rows as build_2hop_rows, TRAIN_CHAIN_FORMS as HOP2_TRAIN_FORMS,
    build_broken_rows as build_2hop_broken,
)

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
ACCEPTED_WEIGHTS = "5921b1b0b679187481183acbb159e4f8747179ef4513baf435cd2c3153318f1b"

# Third-fact phrasings mapping category -> superfamily; question is constant.
TRAIN_THIRD = [
    "The {c} is in the {s} group.",
    "The {c} belongs to the {s} group.",
    "The {c} is a member of the {s} group.",
]
HELD_THIRD = [
    "The {c} is classified in the {s} group.",
    "The {c} is one of the {s} group.",
]
QUESTION = "Is {a} in the {q} group?"
SUPERFAMILIES = sorted(set(SUPERFAMILY.values()))


def build_3hop_rows(entities: list[str], thirds: list[str], split: str, seed: int, count: int) -> list[dict]:
    """Balanced minimal pairs: identical passage, yes on the true superfamily S, no on a
    different superfamily. Cover-balanced across third-fact phrasings."""
    rng = random.Random(seed)
    anchors = [(a, b, fi) for fi in range(len(thirds)) for a in entities for b in PARENT_CATEGORY_MAP]
    rng.shuffle(anchors)
    rows, seen = [], set()
    for a, b, fi in anchors[:count]:
        c = PARENT_CATEGORY_MAP[b]
        s = SUPERFAMILY[c]
        passage = (f"{a} is a young {b}. The {b} is a {c}. "
                   + thirds[fi].format(c=c, s=s))
        others = [x for x in SUPERFAMILIES if x != s]
        s2 = rng.choice(others)
        for ans, q in (("yes", s), ("no", s2)):
            text = f"{passage} {QUESTION.format(a=a, q=q)}\n{ans}."
            if text in seen:
                continue
            seen.add(text)
            rows.append(make_doc(f"h3-{split}-{len(rows):06d}", text, split, f"threehop:{split}:v1"))
    return rows


def build_3hop_broken(entities: list[str], split: str, seed: int, count: int) -> list[dict]:
    """Broken chain: third fact about a DIFFERENT category c2 (superfamily S2), query S2 => no.
    The true chain through c leads to S != S2; passing requires tracking the third fact's subject."""
    rng = random.Random(seed)
    rows, seen = [], set()
    anchors = [(a, b) for a in entities for b in PARENT_CATEGORY_MAP]
    rng.shuffle(anchors)
    for a, b in anchors[:count]:
        c = PARENT_CATEGORY_MAP[b]; s = SUPERFAMILY[c]
        diff = [c2 for c2, s2 in SUPERFAMILY.items() if c2 != c and s2 != s]
        if not diff:
            continue
        c2 = rng.choice(diff); s2 = SUPERFAMILY[c2]
        # yes: third fact about the SAME category c -> chain leads to S
        yes_txt = (f"{a} is a young {b}. The {b} is a {c}. The {c} is in the {s} group. "
                   + f"{QUESTION.format(a=a, q=s)}\nyes.")
        # no: third fact about a DIFFERENT category c2 -> chain through c is broken
        no_txt = (f"{a} is a young {b}. The {b} is a {c}. The {c2} is in the {s2} group. "
                  + f"{QUESTION.format(a=a, q=s2)}\nno.")
        for text in (yes_txt, no_txt):
            if text in seen:
                continue
            seen.add(text)
            rows.append(make_doc(f"h3b-{split}-{len(rows):06d}", text, split, f"threehopbroken:{split}:v1"))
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
    ap.add_argument("--allow-transfer-parent", action="store_true",
                    help="Stage-1 transfer: allow a non-ledger ancestor as parent (still must be "
                         "a verified V2 checkpoint); --no-ledger required. No promotion.")
    ap.add_argument("--transfer-control-weights", default=None,
                    help="Stage-2 transfer: expected weights SHA of the Stage-1 control-prior "
                         "checkpoint; harness-only pin, no promotion. Requires the transfer flags.")
    args = ap.parse_args()

    out = Path(args.out_base) / ("smoke" if args.smoke else f"seed-{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    steps = 100 if args.smoke else args.steps

    # No ledger parent is needed for a research-only transfer arm; the ledger records
    # Windows-absolute paths and is unavailable in a fresh Linux checkout. Canonical runs
    # (without --no-ledger) keep full ledger validation.
    ledger_parent = {} if args.no_ledger else accepted(LEDGER)
    est = load(Path(args.parent_checkpoint))
    if args.allow_transfer_parent:
        if not args.no_ledger:
            raise SystemExit("--allow-transfer-parent requires --no-ledger")
        CANONICAL = {ACCEPTED_WEIGHTS,  # current accepted c91a3c2d
                     "5921b1b0b679187481183acbb159e4f8747179ef4513baf435cd2c3153318f1b",  # 2-prior arm
                     "5093732c0d0783260f3385c3cd0cd43bce25626c3fa1a40c785b418705cab72e"}  # 1-prior arm
        if args.transfer_control_weights is not None:
            if est["weights_sha256"] != args.transfer_control_weights:
                raise SystemExit("transfer control parent SHA mismatch")
        elif est["weights_sha256"] not in CANONICAL:
            raise SystemExit("transfer parent is not a verified canonical V2 checkpoint")
        parent = dict(ledger_parent)
        parent.update({"weights_sha256": est["weights_sha256"],
                       "checkpoint": str(Path(args.parent_checkpoint).resolve()),
                       "checkpoint_sha256": file_sha256(Path(args.parent_checkpoint)),
                       "lesson_id": est["lesson_id"]})
        print(f"TRANSFER Parent (non-ledger): {parent['lesson_id']} | {parent['weights_sha256'][:16]}", flush=True)
    else:
        if est["weights_sha256"] != ACCEPTED_WEIGHTS or ledger_parent["weights_sha256"] != ACCEPTED_WEIGHTS:
            raise SystemExit("parent is not the canonical accepted student")
        parent = ledger_parent
        print(f"Parent: {parent['lesson_id']} | {parent['weights_sha256'][:16]}", flush=True)
    pstate = est

    train_chain = build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, "train", args.seed, count=3000)
    sealed_chain = build_3hop_rows(SEALED_NONCE, TRAIN_THIRD, "sealed", EXAM_SEED, count=120)
    held_chain = build_3hop_rows(SEALED_NONCE, HELD_THIRD, "held_tpl", EXAM_SEED, count=80)
    broken_exam = build_3hop_broken(SEALED_NONCE, "broken", EXAM_SEED, count=60)
    train_broken = build_3hop_broken(TRAIN_NONCE, "train", args.seed, count=2000)

    tok = ByteBPE.load(TOKENIZER)
    # retention exams: 2-hop + category (just-accepted), plus older skills
    hop2_exam = build_2hop_rows(SEALED_NONCE, HOP2_TRAIN_FORMS, "development", EXAM_SEED, count=80)
    cat_exam = build_category_rows(SEALED_NONCE, CAT_TRAIN_FORMS, "development", EXAM_SEED, count=80)
    all_pairs = [(a, b) for a in SR_NOUNS for b in SR_NOUNS if a != b]
    random.Random(606).shuffle(all_pairs)
    patient_exam = make_patient_rows([random.Random(606).sample(SR_NOUNS, 2) for _ in range(60)], "development")
    abstain_exam = rg.abstain_exam_rows(SR_NOUNS, 60, "development", "h3_uae", 707)
    twofact_exam = nf.build_mirrored(make_twofact_items(EXAM_SEED + 9, 60), "development")
    agent_exam = role_rows(all_pairs[800:830], "development", agent_only=True)
    fact_exam = fact_rows([(s, p, f) for s in sorted({w for ws in THEMES.values() for w in ws})
                           for p in PURPOSES for f in range(len(CF_FORMS))][1800:1860], "development")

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
    hop2_train = build_2hop_rows(TRAIN_NONCE, HOP2_TRAIN_FORMS, "train", args.seed, count=3000)
    cat_rehearsal = build_category_rows(TRAIN_NONCE, CAT_TRAIN_FORMS, "train", args.seed, count=1200)
    rehearsal = (cued_train + cue_free_variant(cued_train, "train") + early
                 + greeting_rows(NAMES_TRAIN, "train") + role_rows(all_pairs[:300], "train")
                 + word_class_rows(all_pairs[:20], "train") + transform_rows(all_pairs[:200], "train")
                 + construction_rows(construct_combs[:400], "train") + paragraph_rows(triples[:400], "train")
                 + fact_rows(single_combs[:500], "train")
                 + nf.build_contrast(make_twofact_items(args.seed + 10, 2000), "train")
                 + rg.abstain_contrast_rows(abst_items, "train", "h3_uac")
                 + hop2_train + cat_rehearsal)

    retention_rows = load_prior_records(pstate)
    retention_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))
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
                           lesson_id="V2/comprehension/three-hop-integration", training_ids=training_ids,
                           development_ids=dev_ids, answer_masked=True,
                           allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0)

    t0 = time.time()
    report = train(records, tok, out, opts, _continuation=origin)
    wall = round(time.time() - t0, 2)
    state = load(report["checkpoint"])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)
    scores = {
        "sealed_3hop": detailed_exam(model, tokenizer, sealed_chain),
        "held_3hop": detailed_exam(model, tokenizer, held_chain),
        "broken_3hop": detailed_exam(model, tokenizer, broken_exam),
        "twohop": detailed_exam(model, tokenizer, hop2_exam),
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

    sc, hc, bk = scores['sealed_3hop'], scores['held_3hop'], scores['broken_3hop']
    checks = {
        'sealed>=0.95': sc['exact_accuracy'] >= 0.95,
        'sealed_yes>=0.95': sc['yes_recall'] >= 0.95,
        'sealed_no>=0.95': sc['no_recall'] >= 0.95,
        'held>=0.90': hc['exact_accuracy'] >= 0.90,
        'broken>=0.90': bk['exact_accuracy'] >= 0.90,
        'termination': all(v['termination_rate'] >= 1.0 for v in scores.values()),
        **{f'ret_{k}>=0.95': scores[k]['exact_accuracy'] >= 0.95 for k in ['twohop','category','agent','patient','twofact','abstain','facts']},
        'letter<=0.40': (after - before) <= 0.40,
    }
    passed = all(checks.values())
    result = {'lesson_id': 'V2/comprehension/three-hop-integration', 'seed': args.seed, 'steps': steps,
              'wall_time_sec': wall, 'passed': passed, 'failed_gates': [k for k, v in checks.items() if not v],
              'scores': {k: {'n': v['n'], 'acc': v['exact_accuracy'], 'yes_rec': v['yes_recall'],
                             'no_rec': v['no_recall'], 'term': v['termination_rate']} for k, v in scores.items()},
              'letter_loss_before': before, 'letter_loss_after': after,
              'weights': state['weights_sha256'], 'checkpoint': str(report['checkpoint'])}
    (out / 'eval_results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f"Status: {'PASSED' if passed else 'FAILED'} | failed={result['failed_gates']} | "
          f"sealed={sc['exact_accuracy']} yes={sc['yes_recall']} no={sc['no_recall']} | "
          f"held={hc['exact_accuracy']} broken={bk['exact_accuracy']} | abstain={scores['abstain']['exact_accuracy']} "
          f"twohop={scores['twohop']['exact_accuracy']}", flush=True)


if __name__ == '__main__':
    main()
