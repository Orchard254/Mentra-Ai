"""Novel-token role composition — pre-registered in NOVEL_TOKEN_PLAN.md.

Train role answers on composed unfamiliar nouns (varied operands, held-out
combinations) so the role pathway routes agent identity through the composition
operation K1 already taught. Keep frequency crossing (common patient) and full
rehearsal. No new parameters, no architecture/tokenizer change.
Usage: python scripts/novel_token_roles.py --steps 3500
Output: output/novel-token-roles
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
from semantic_roles import NOUNS as SR_NOUNS, role_rows
from surface_form import PRIOR_EXAMS, cue_free_variant
from theme_composition import THEMES, construction_rows, paragraph_rows
from transformations import transform_rows
from word_classes import word_class_rows

import negative_facts as nf
import role_generalization as rg

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
OUT = Path("output/novel-token-roles")
CONSENT = "Owner-authorized original deterministic exercises 2026-11-21."
CONSONANTS = "mbtdnprskg"
VOWELS = "aeiou"
FREQUENT = set("dog cat boy girl teacher farmer man woman mother father brother sister "
               "child baker driver doctor nurse friend juma ado wanjiku otieno".split())


def doc(ident: str, text: str, split: str) -> dict:
    return {
        "id": ident, "text": text, "license": "owner-authorized", "consent": CONSENT,
        "provenance": "novel_token_roles_v1", "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "language": "en", "stage": "sentences", "split": split,
        "family": f"ntr:{split}:v1", "template_family": f"ntr:{split}:v1",
        "version": "1.0.0", "storage_location": f"output/novel-token-roles/data/{split}.jsonl",
        "approved": True, "answer_prefix": "",
    }


def composed_pairs(seed: int, wide: bool = False) -> tuple[list[tuple], list[tuple]]:
    """Syllable pairs split by COMBINATION; parts (syllables) shared, combos disjoint."""
    consonants = CONSONANTS + "hjwfv" if wide else CONSONANTS
    syl = [c + v for c in consonants for v in VOWELS]
    rng = random.Random(seed)
    combos = [(a, b) for a in syl for b in syl if a != b]
    rng.shuffle(combos)
    half = len(combos) // 2
    return combos[:half], combos[half:]


def role_rows_from(combo: tuple[str, str], patient: str, split: str, tag: str, idx: int,
                   scaffold: bool = False) -> list[dict]:
    a, b = combo
    agent = a + b  # composed novel noun
    passage = f"The {agent} chased the {patient}."
    rows = [
        doc(f"{tag}-{split}-{idx:06d}a", f"{passage} Who chased the {patient}?\nThe {agent}.", split),
        doc(f"{tag}-{split}-{idx:06d}b", f"{passage} Who did the {agent} chase?\nThe {patient}.", split),
    ]
    if scaffold and SCAFFOLD_TOKENIZER[0] is not None:
        # Partial-answer rows teach exact byte-pair completion: the prompt reveals
        # the first token of the agent and the target is the remaining exact byte
        # sequence + period. This forces the readout to select the RARE byte token
        # rather than a frequent one. Full-answer rows keep inference behaviour; the
        # mix fades assistance. Exam rows never use scaffolds.
        tok = SCAFFOLD_TOKENIZER[0]
        enc = tok.encode(agent)
        reveal = tok.decode(enc[:1])
        rest = tok.decode(enc[1:])
        if rest:
            rows.append(doc(f"{tag}-{split}-{idx:06d}s",
                            f"{passage} Who chased the {patient}?\nThe {reveal}\n{rest}.", split))
    return rows


SCAFFOLD_TOKENIZER = [None]  # set in main()


def build_split(combos: list[tuple], n: int, split: str, tag: str, seed: int,
                contrast: bool = False, scaffold: bool = False) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    common = sorted(FREQUENT)
    syllables = sorted({s for combo in combos for s in combo})
    # This is the TRAIN set passed in; composed_pairs() partitions ALL CVxCV pairs,
    # so a pair NOT here is a held-out dev combination. Never draw a contrast
    # partner from those or a dev agent leaks into TRAIN.
    combo_set = set(combos)
    for i in range(n):
        a, b = combos[i % len(combos)]
        patient = rng.choice(common)  # common patient keeps the prior suppressed
        rows.extend(role_rows_from((a, b), patient, split, tag, i, scaffold))
        if contrast:
            # Minimal pair: same first syllable, DIFFERENT second syllable, same
            # patient and frame. The only difference is the second-syllable agent
            # token, forcing the model to read it rather than default to a
            # frequent ending. Both members are correct answers in their own row.
            # Require (a, b2) to be a TRAIN combination too: (a, s) not in combos
            # would be a held-out dev combination, leaking a dev agent into TRAIN.
            candidates = [s for s in syllables if s != b and (a, s) in combo_set]
            if candidates:
                b2 = rng.choice(candidates)
                rows.extend(role_rows_from((a, b2), patient, split, tag + "c", i))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--learning-rate", type=float, default=1.5e-4)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--letter-rows", type=int, default=1500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--syllable-contrast", action="store_true",
                    help="add same-first-syllable minimal pairs to force second-syllable reading")
    ap.add_argument("--wide-syllables", action="store_true",
                    help="expand the CV syllable inventory for more varied operands")
    ap.add_argument("--train-pairs", type=int, default=0, help="override number of train pairs")
    ap.add_argument("--scaffold", action="store_true",
                    help="add partial-answer rows that train exact byte-pair completion, then fade")
    args = ap.parse_args()

    out = Path(args.out) if args.out else OUT
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)

    parent = accepted(LEDGER)
    pstate = load(parent["checkpoint"])

    train_combos, dev_combos = composed_pairs(11, args.wide_syllables)
    if args.scaffold:
        SCAFFOLD_TOKENIZER[0] = ByteBPE.load(TOKENIZER)
    n_train = args.train_pairs or (900 if args.syllable_contrast else 1800)  # pairs double when contrast is on
    train_rows = build_split(train_combos, n_train, "train", "ntr", 21,
                             args.syllable_contrast, args.scaffold)
    new_exam = build_split(dev_combos, 120, "development", "nte", 22)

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
        r["id"] = r["id"].replace("nc-train-", "ntr2f-train-")

    rehearsal = (cued_train + cue_free_variant(cued_train, "train") + early
                 + greeting_rows(NAMES_TRAIN, "train")
                 + role_rows(all_pairs[:300], "train")
                 + word_class_rows(all_pairs[:20], "train")
                 + transform_rows(all_pairs[:200], "train")
                 + construction_rows(construct_combs[:400], "train")
                 + paragraph_rows(triples[:400], "train")
                 + fact_rows(single_combs[:600], "train")
                 + passage_rows(passage_items[:400], "train")
                 + twofact + rg.abstain_contrast_rows(abst_items, "train", "ntra"))

    prior_exams = {name: read_jsonl(path) for name, path in PRIOR_EXAMS.items()}
    cuefree_dev = cue_free_variant([r for rows in prior_exams.values() for r in rows], "development")
    abst_exam = rg.abstain_exam_rows(SR_NOUNS, 60, "development", "ntae", 707)
    verify_exam = nf.build_mirrored(make_twofact(505, 60), "development")
    greeting_exam = greeting_rows(NAMES_DEV[:5], "development")
    role_exam = role_rows(all_pairs[800:820], "development")
    wc_exam = word_class_rows(all_pairs[800:805], "development")
    tf_exam = transform_rows(all_pairs[800:810], "development")
    construct_exam = construction_rows(construct_combs[2000:2060], "development")
    paragraph_exam = paragraph_rows(triples[2000:2060], "development")
    fact_exam = fact_rows(single_combs[1800:1860], "development")
    passage_exam = passage_rows(passage_items[400:460], "development")

    plan = {
        "schema": "mentra-novel-token-roles-v1",
        "lesson_id": ("V2/comprehension/novel-token-scaffold" if args.scaffold else
                      "V2/comprehension/novel-token-wide" if args.wide_syllables else
                      "V2/comprehension/novel-token-contrast" if args.syllable_contrast else
                      "V2/comprehension/novel-token-roles"),
        "parent_lesson": parent["lesson_id"],
        "mechanism": ("scaffolded exact byte-pair completion" if args.scaffold else
                      "wide syllable inventory" if args.wide_syllables else
                      "composed-noun role minimal pairs + second-syllable contrast"
                      if args.syllable_contrast else "composed-noun role minimal pairs"),
        "train_combos": len(train_combos), "dev_combos": len(dev_combos),
        "train_rows": len(train_rows), "held_out_rows": len(new_exam),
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
    report = train(records, ByteBPE.load(TOKENIZER), out, opts, _continuation=origin)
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
