"""Preregistered word-formation lesson: canonical new-lesson continuation."""
from __future__ import annotations

import argparse, hashlib, json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.artifacts.checkpoints import file_sha256
from mentra.curriculum.planner import accepted
from mentra.data.documents import load_documents, windows
from mentra.evaluation.language import next_token_metrics
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from consolidate_lessons import load_prior_records, read_jsonl
from category_relation_lesson import detailed_exam, make_doc
from word_formation_data import derived

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
DATA = ROOT / "datasets/curricula/word_formation"

import importlib.util
_spec = importlib.util.spec_from_file_location("wf_data", ROOT / "scripts/word_formation_data.py")
_wf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_wf)


def randomize_derived_words(rows: list[dict], seed: int) -> list[dict]:
    """Control arm: pair each distinct root with a different derived word."""
    rng = random.Random(seed)
    roots = sorted({row["family_id"].split(":", 1)[1] for row in rows})
    if len(roots) < 2:
        return rows
    offset = rng.randrange(1, len(roots))
    shuffled_roots = roots[offset:] + roots[:offset]
    mapping = {root: derived(other) for root, other in zip(roots, shuffled_roots)}
    for row in rows:
        root = row["family_id"].split(":", 1)[1]
        if derived(root) not in row["text"]:
            continue
        wrong = mapping[root]
        row["text"] = row["text"].replace(derived(root), wrong)
        row["sha256"] = hashlib.sha256(row["text"].encode()).hexdigest()
    return rows


def load_rows(split: str) -> list[dict]:
    return load_documents(DATA / f"{split}.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--seed", type=int, default=27182)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parent-checkpoint", required=True)
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--random-labels", action="store_true")
    args = ap.parse_args()

    ledger_parent = {} if args.no_ledger else accepted(LEDGER)
    est = load(Path(args.parent_checkpoint))
    if not args.no_ledger:
        supplied_checkpoint = Path(args.parent_checkpoint)
        if est["weights_sha256"] != ledger_parent["weights_sha256"]:
            raise SystemExit("parent checkpoint weights do not match the current accepted student")
        if file_sha256(supplied_checkpoint) != ledger_parent["checkpoint_sha256"]:
            raise SystemExit("parent checkpoint bytes do not match the current accepted checkpoint")
    parent = ledger_parent if not args.no_ledger else {"weights_sha256": est["weights_sha256"],
                                                       "checkpoint": str(Path(args.parent_checkpoint).resolve()),
                                                       "checkpoint_sha256": file_sha256(Path(args.parent_checkpoint)),
                                                       "lesson_id": est["lesson_id"]}
    pstate = est
    tok = ByteBPE.load(TOKENIZER)

    train_rows = load_rows("train")
    dev_rows = load_rows("development")
    if args.random_labels:
        randomize_derived_words(train_rows, args.seed)
    sealed_rows = load_rows("sealed")
    comp_exam = [r for r in sealed_rows if r["component"] != "generation"]
    gen_exam = [r for r in sealed_rows if r["component"] == "generation"]

    retention_rows = load_prior_records(pstate)
    retention_ids = tuple(sorted({i for i, _h, s in pstate["sources"]["receipts"] if s == "development"}))

    records, seen = [], set()
    for r in retention_rows + train_rows + dev_rows:
        key = " ".join(r["text"].casefold().split())
        if r["id"] in seen or key in seen:
            continue
        seen.add(r["id"]); seen.add(key); records.append(r)

    training_ids = tuple(r["id"] for r in train_rows if r["id"] in seen)
    dev_ids = tuple(r["id"] for r in dev_rows if r["id"] in seen)
    origin = {**pstate, "replay_ids": (), "retention_ids": tuple(i for i in retention_ids if i in seen),
               "parent": {"sha256": parent["checkpoint_sha256"], "weights_sha256": parent["weights_sha256"],
                          "lesson_id": parent["lesson_id"], "path": parent["checkpoint"]}}

    steps = 100 if args.smoke else args.steps
    out = Path(args.out_base) / ("smoke" if args.smoke else f"seed-{args.seed}")
    opts = LanguageOptions(total_steps=steps, sequence_length=64, batch_size=8,
                           learning_rate=1.5e-4, eval_every=max(250, steps // 5),
                           profile="foundation", stages=("letters", "sentences"),
                           lesson_id="V2/language/productive-word-formation",
                           training_ids=training_ids, development_ids=dev_ids,
                           answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
                           max_runtime_seconds=3600.0)
    t0 = time.time()
    report = train(records, tok, out, opts, _continuation=origin)
    wall = round(time.time() - t0, 2)
    state = load(report["checkpoint"])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)
    scores = {
        "sealed_comprehension": detailed_exam(model, tokenizer, comp_exam),
        "sealed_generation": detailed_exam(model, tokenizer, gen_exam, max_new_tokens=20),
    }
    prior_win = windows(retention_rows, tok, 64, split="development")
    before = next_token_metrics(restore_model(load(Path(parent["checkpoint"]))), prior_win)["loss"]
    after = next_token_metrics(model, prior_win)["loss"]
    checks = {
        "sealed_comprehension>=0.90": scores["sealed_comprehension"]["exact_accuracy"] >= 0.90,
        "sealed_generation>=0.90": scores["sealed_generation"]["exact_accuracy"] >= 0.90,
        "comp_yes>=0.95": scores["sealed_comprehension"]["yes_recall"] >= 0.95,
        "comp_no>=0.95": scores["sealed_comprehension"]["no_recall"] >= 0.95,
        "gen_yes>=0.95": scores["sealed_generation"]["yes_recall"] >= 0.95,
        "gen_no>=0.95": scores["sealed_generation"]["no_recall"] >= 0.95,
        "termination": all(v["termination_rate"] >= 1.0 for v in scores.values()),
        "letter<=0.40": (after - before) <= 0.40,
    }
    # retention is measured by next-token loss above; also require all nine prior exams
    try:
        import evaluate_auxiliary_candidates as ev
        prior_exams = ev.build_prior_exams()
    except Exception as error:
        raise RuntimeError(
            "cannot construct prior-skill retention exams; refusing to omit retention gates"
        ) from error
    required_prior_exams = {
        "twohop", "category", "threehop", "threehop_broken", "patient",
        "abstain", "twofact", "agent", "facts",
    }
    if not isinstance(prior_exams, dict) or set(prior_exams) != required_prior_exams:
        raise RuntimeError(
            "prior-skill retention exam inventory is incomplete; "
            f"expected {sorted(required_prior_exams)}, got "
            f"{sorted(prior_exams) if isinstance(prior_exams, dict) else type(prior_exams).__name__}"
        )
    for name, rows in prior_exams.items():
        if not rows:
            raise RuntimeError(f"prior-skill retention exam is empty: {name}")
        checks[f"prior_{name}>=0.95"] = detailed_exam(model, tokenizer, rows)["exact_accuracy"] >= 0.95
    passed = all(checks.values())
    result = {"lesson_id": "V2/language/productive-word-formation", "seed": args.seed,
              "steps": steps, "wall_time_sec": wall, "passed": passed,
              "failed_gates": [k for k, v in checks.items() if not v],
              "scores": {k: {"n": v["n"], "acc": v["exact_accuracy"], "yes_rec": v["yes_recall"],
                             "no_rec": v["no_recall"], "term": v["termination_rate"]}
                         for k, v in scores.items()},
              "letter_loss_before": before, "letter_loss_after": after,
              "weights": state["weights_sha256"], "checkpoint": str(report["checkpoint"])}
    (out / "eval_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Status: {'PASSED' if passed else 'FAILED'} | failed={result['failed_gates']} | "
          f"comp={scores['sealed_comprehension']['exact_accuracy']} "
          f"gen={scores['sealed_generation']['exact_accuracy']} | letter_delta={after-before:.4f}")


if __name__ == "__main__":
    main()
