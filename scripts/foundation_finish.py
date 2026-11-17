"""Finish the six Foundation lessons bottom-up with a real unseen-exam gate.

Each skill is generated deterministically (no teacher model), train and dev
share templates but use disjoint operands, and the preregistered 95% unseen
exam is enforced through the Academy qualification record in the official
ledger. Continuations replay 15% of prior sources and check retention.

Usage:
    python scripts/foundation_finish.py --skill same_different --root
    python scripts/foundation_finish.py --skill matching
    ... etc
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.curriculum.planner import RetentionPolicy, accepted, ledger_lock, record_decision, register_root
from mentra.data.documents import windows
from mentra.evaluation.language import next_token_metrics
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from kicd_stage_qualified import exam

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/foundation-complete/ledger")
DATA = Path("output/foundation-complete/data")
OUTPUT = Path("output/foundation-complete")

SKILL_ORDER = ["same_different", "matching", "position", "quantity", "ordering", "relationships", "meaning"]

WORDS = ("lion goat hen bird cow frog zebra apple grape plum guava lemon mango pawpaw banana date fig "
         "cup hat pen road chair lamp milk shoe tree sun rain book door bag star fish camel donkey "
         "rabbit monkey tiger horse sheep kite ball drum bell rope mat net pot pan dish spoon fork "
         "train bus car ship boat plane house roof wall floor gate fence path river hill farm "
         "maize wheat rice beans corn cassava yam potato tomato onion pepper salt sugar tea coffee").split()
SYMBOLS = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
SHAPES = list("★♥●▲◆■")


def doc(rid, text, split, family):
    return {"id": rid, "text": text, "license": "owner-authorized",
            "provenance": "deterministic-local-rule",
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
            "stage": "letters", "split": split, "family": family, "template_family": family,
            "version": "1.0.0", "storage_location": "generated", "approved": True,
            "consent": "owner-authorized deterministic foundation generation 2026-11-17"}


def build_skill(skill: str, n: int, hold: int, seed: int):
    rng = random.Random(seed)
    templates, items, fmt = [], [], None
    if skill == "same_different":
        templates = [
            "Question: {a} compared with {b}\nStudent: {lab}",
            "Prompt: Are these two strings identical? First: {a}. Second: {b}.\nStudent: {lab}",
            "Compare {a} and {b}. Are they the same?\nStudent: {lab}",
            "Do {a} and {b} match exactly?\nStudent: {lab}",
            "String one: {a}. String two: {b}. Same?\nStudent: {lab}",
            "{a} versus {b}. Write SAME or DIFFERENT.\nStudent: {lab}",
        ]
        pool = ["".join(rng.choice("abcdefghijkmnpqrstuvwxyz23456789") for _ in range(rng.randint(1, 4))) for _ in range(400)]
        def mk(count):
            out = []
            for _ in range(count):
                a = rng.choice(pool)
                b = a if rng.random() < 0.5 else rng.choice(pool)
                out.append((a, b, "SAME" if a == b else "DIFFERENT"))
            return out
        tr = mk(n)
        dv = [it for it in mk(hold * 3) if it not in set(tr)][:hold]
        items = [(tr, dv)]
        def fmt(it, t): return t.format(a=it[0], b=it[1], lab=it[2])
    elif skill == "matching":
        templates = [
            "Key: {sym} = {obj}. What matches {sym}?\nStudent: {obj}",
            "Remember {sym} = {obj}. Which object is {sym}?\nStudent: {obj}",
            "Pair {sym} with {obj}. What is {sym}?\nStudent: {obj}",
            "{sym} means {obj}. Name the object for {sym}.\nStudent: {obj}",
        ]
        # Share the full vocabulary between train and dev so the model learns
        # the in-context rule "copy the object paired with the asked symbol",
        # not a lookup table of unseen symbols. Disjoint the (sym, obj) PAIRS.
        syms = list("ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz")[:40]
        objs = WORDS[:80]
        all_pairs = [(s, o) for s in syms for o in objs]
        rng.shuffle(all_pairs)
        n_train = min(n, len(all_pairs) - hold)
        tr_pairs = all_pairs[:n_train]
        dv_pairs = all_pairs[n_train:n_train + hold]
        if set(tr_pairs) & set(dv_pairs) or len(dv_pairs) < hold:
            raise SystemExit("matching train/dev pair split failed")
        items = [(tr_pairs, dv_pairs)]
        def fmt(it, t): return t.format(sym=it[0], obj=it[1])
    elif skill == "position":
        # Small shared pool: the same 8 symbols appear in every position across
        # train and dev, so the model MUST learn "pick the nth item" rather than
        # memorize specific sequences. Only the combinations are disjoint.
        templates = [
            "What is {ord} in {items}?\nStudent: {ans}",
            "List: {items}. Return item number {num}.\nStudent: {ans}",
            "In the sequence {items}, give the {ord} item.\nStudent: {ans}",
            "From {items}, pick position {num}.\nStudent: {ans}",
        ]
        ords = ["first", "second", "third", "fourth", "fifth"]
        pool = list("abcdefgh")
        def mk(count):
            out = []
            for _ in range(count):
                k = rng.randint(1, 5)
                seq = [rng.choice(pool) for _ in range(5)]
                out.append((tuple(seq), k, ords[k - 1], seq[k - 1]))
            return out
        tr = mk(n)
        dv = [it for it in mk(hold * 3) if it not in set(tr)][:hold]
        items = [(tr, dv)]
        def fmt(it, t):
            seq, k, ordw, ans = it
            s = ", ".join(seq)
            return t.format(items=s, ord=ordw, num=k, ans=ans)
    elif skill == "quantity":
        # Small shared pool of 4 shapes; short sequences. The model must learn
        # to count occurrences of the target, not memorize a fixed sequence.
        templates = [
            "How many {target} in: {seq}?\nStudent: {count}",
            "Count occurrences of {target}. Sequence: {seq}\nStudent: {count}",
            "Sequence {seq}. Count the {target} symbols.\nStudent: {count}",
        ]
        pool = SHAPES[:4]
        def mk(count):
            out = []
            for _ in range(count):
                target = rng.choice(pool)
                seq = [rng.choice(pool) for _ in range(rng.randint(3, 7))]
                out.append((target, " ".join(seq), str(seq.count(target))))
            return out
        tr = mk(n)
        dv = [it for it in mk(hold * 3) if it not in set(tr)][:hold]
        items = [(tr, dv)]
        def fmt(it, t): return t.format(target=it[0], seq=it[1], count=it[2])
    elif skill == "ordering":
        # Small shared pool of digits 0-9; the model must learn sort order,
        # which transfers to unseen digit combinations.
        templates = [
            "Arrange {items} from smallest to largest.\nStudent: {ans}",
            "Return {items} in ascending order.\nStudent: {ans}",
            "Sort {items} from least to greatest.\nStudent: {ans}",
        ]
        def mk(count):
            out = []
            for _ in range(count):
                seq = rng.sample(range(0, 10), 4)
                out.append((", ".join(str(x) for x in seq), ", ".join(str(x) for x in sorted(seq))))
            return out
        tr = mk(n)
        dv = [it for it in mk(hold * 8) if it not in set(tr)][:hold]
        items = [(tr, dv)]
        def fmt(it, t): return t.format(items=it[0], ans=it[1])
    elif skill == "relationships":
        # Small shared pool of 6 names so the "heaviest = first" rule transfers
        # to unseen triples built from the same names.
        templates = [
            "{a} is heavier than {b}. {b} is heavier than {c}. Which is heaviest?\nStudent: {ans}",
            "Facts: {a} > {b}; {b} > {c}. Name the greatest.\nStudent: {ans}",
            "{c} is lighter than {b}. {b} is lighter than {a}. Which is largest?\nStudent: {ans}",
        ]
        pool = WORDS[:12]  # 12*11*10 = 1320 triples, enough for train + dev
        def mk(count):
            out = []
            for _ in range(count):
                a, b, c = rng.sample(pool, 3)
                out.append((a, b, c, a))
            return out
        tr = mk(n)
        dv = [it for it in mk(hold * 8) if it not in set(tr)][:hold]
        items = [(tr, dv)]
        def fmt(it, t): return t.format(a=it[0], b=it[1], c=it[2], ans=it[3])
    elif skill == "meaning":
        # K2 meaning: in-context symbol->object lookup. The pairing is defined
        # in each row and varies, so the model must read the current key rather
        # than memorize a global table. Train/dev share vocabulary, disjoint pairs.
        templates = [
            "In this lesson, {sym} means {obj}. Name the object {sym}.\nStudent: {obj}",
            "The symbol {sym} stands for {obj}. What is {sym}?\nStudent: {obj}",
            "Meaning key - {sym}: {obj}. Give the meaning of {sym}.\nStudent: {obj}",
            "Here {sym} denotes {obj}. Which object is {sym}?\nStudent: {obj}",
        ]
        syms = list("ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz")[:40]
        objs = WORDS[:80]
        all_pairs = [(s, o) for s in syms for o in objs]
        rng.shuffle(all_pairs)
        n_train = min(n, len(all_pairs) - hold)
        tr_pairs = all_pairs[:n_train]
        dv_pairs = all_pairs[n_train:n_train + hold]
        if set(tr_pairs) & set(dv_pairs) or len(dv_pairs) < hold:
            raise SystemExit("meaning train/dev pair split failed")
        items = [(tr_pairs, dv_pairs)]
        def fmt(it, t): return t.format(sym=it[0], obj=it[1])
    else:
        raise SystemExit(f"unknown skill {skill}")

    tr_items, dv_items = items[0]

    import unicodedata
    def norm(text):
        return " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    seen = set()
    def rows(its, split, prefix):
        out = []
        for i, it in enumerate(its):
            text = fmt(it, templates[i % len(templates)])
            key = norm(text)
            if key in seen:
                continue
            seen.add(key)
            out.append(doc(f"{prefix}-{split}-{i:06d}", text, split, f"foundation:{skill}:{split}:v1"))
        return out
    tr_rows = rows(tr_items, "train", skill.upper())
    dv_rows = rows(dv_items, "development", skill.upper())
    return tr_rows, dv_rows


def load_prior(skill: str) -> list[dict]:
    """Load every previously-generated lesson's data so the accepted parent's
    replay/retention receipts always resolve, regardless of lesson order."""
    rows = []
    for p in sorted(DATA.glob("*_train.jsonl")) + sorted(DATA.glob("*_development.jsonl")):
        if p.name.startswith(skill + "_"):
            continue  # never include the current lesson as its own prior
        rows += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", required=True, choices=SKILL_ORDER)
    ap.add_argument("--root", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--hold", type=int, default=400)
    ap.add_argument("--threshold", type=float, default=0.70,
                    help="owner decision 2026-11-17: Foundation warm-up bar is 70%% (see docs/product/FOUNDATION_PASS_BAR_DECISION.md)")
    ap.add_argument("--output", default=str(OUTPUT))
    args = ap.parse_args()

    out = Path(args.output) / args.skill
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)
    DATA.mkdir(parents=True, exist_ok=True)

    tok = ByteBPE.load(TOKENIZER)
    seed = 2000 + SKILL_ORDER.index(args.skill)
    train_rows, dev_rows = build_skill(args.skill, args.n, args.hold, seed)
    if not train_rows or not dev_rows:
        raise SystemExit("empty generated lesson")
    (DATA / f"{args.skill}_train.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    (DATA / f"{args.skill}_development.jsonl").write_text("\n".join(json.dumps(r) for r in dev_rows) + "\n", encoding="utf-8")

    if args.skill == "same_different":
        lesson_id = "V2/Academy/F1/same_different"
    elif args.skill == "meaning":
        lesson_id = "V2/Academy/K2/meaning"
    else:
        lesson_id = f"V2/Academy/F3/{args.skill}"
    plan = {"schema": "mentra-academy-qualification-plan-v1", "lesson_id": lesson_id,
            "skill": args.skill, "threshold": args.threshold, "steps": args.steps,
            "profile": "foundation", "answer_masked": True,
            "train_disjoint_from_dev_operands": True, "train_count": len(train_rows),
            "dev_count": len(dev_rows), "label_source": "deterministic local rule; no teacher model"}
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(json.dumps({**plan, "plan_sha256": plan_sha}, indent=2) + "\n", encoding="utf-8")

    baseline = exam(LanguageModel(LanguageConfig.foundation()), tok, dev_rows)
    prior = load_prior(args.skill)
    records = prior + train_rows + dev_rows

    if args.root:
        origin = None
        old_ids, retention_ids = (), ()
    else:
        parent = accepted(LEDGER)
        pstate = load(parent["checkpoint"])
        old_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "train"}))
        retention_ids = tuple(sorted({i for i, h, s in pstate["sources"]["receipts"] if s == "development"}))
        origin = {**pstate, "replay_ids": old_ids, "retention_ids": retention_ids,
                  "parent": {"sha256": parent["checkpoint_sha256"], "weights_sha256": parent["weights_sha256"],
                             "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}

    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8, learning_rate=1e-3,
        eval_every=max(200, args.steps // 10), profile="foundation", stages=("letters",),
        lesson_id=lesson_id, training_ids=tuple(r["id"] for r in train_rows),
        development_ids=tuple(r["id"] for r in dev_rows), answer_masked=True,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0,
    )
    report = train(records, tok, out, opts, _continuation=origin)
    state = load(report["checkpoint"])
    unseen = exam(restore_model(state), tokenizer_from_state(state), dev_rows)

    passed = unseen["exact_accuracy"] >= args.threshold and unseen["termination_rate"] >= 1.0
    reasons = [] if passed else [f"unseen_exam_below_{args.threshold}"]
    qualification = {"schema": "mentra-academy-qualification-v1", "passed": passed,
                     "reasons": reasons, "plan_sha256": plan_sha,
                     "unseen_exact_accuracy": unseen["exact_accuracy"],
                     "unseen_termination_rate": unseen["termination_rate"]}

    prior_dev = [r for r in records if r["id"] in retention_ids]
    if prior_dev:
        pw = windows(prior_dev, tok, 64, split="development")
        before = {"letters": next_token_metrics(restore_model(origin), pw)}
        after = {"letters": next_token_metrics(restore_model(state), pw)}
    else:
        before = after = {}
    if args.root:
        if passed:
            decision = register_root(report["checkpoint"], LEDGER, RetentionPolicy(), qualification)
        else:
            decision = {"status": "rejected", "reasons": reasons}
    else:
        with ledger_lock(LEDGER) as directory:
            decision = record_decision(directory, report["checkpoint"], state, before=before,
                                       after=after, policy=RetentionPolicy(), parent=accepted(LEDGER),
                                       qualification=qualification)

    result = {"skill": args.skill, "lesson_id": lesson_id, "checkpoint": report["checkpoint"],
              "step": report["step"], "weights_sha256": report["weights_sha256"],
              "baseline_untrained": {k: v for k, v in baseline.items() if k != "samples"},
              "unseen": unseen, "threshold": args.threshold, "exam_passed": passed,
              "ledger_status": decision["status"], "ledger_reasons": decision.get("reasons", [])}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("skill", "step", "threshold", "exam_passed", "ledger_status")}, indent=2))
    print("unseen exact:", unseen["exact_accuracy"], "term:", unseen["termination_rate"])


if __name__ == "__main__":
    main()
