"""Matched fixed-mapping repetition versus contrasting Academy TRAIN mappings."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import random
import time

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import atomic_json, load, save, tokenizer_from_state
from mentra.inference.student import Student
from mentra.modeling.language import LanguageConfig
from mentra.tokenization.bpe import digest
from mentra.training.exercises import _batch
from mentra.training.language import LanguageOptions, learning_rate
from train_academy_pilot import assess, dataset, mapping, supervised


def anchors(train: list[dict]) -> list[dict]:
    """Both arms receive identical independently verified target coverage."""
    result = []
    for source in train:
        if source["split"] != "train":
            raise ValueError("only TRAIN may author practice")
        a, av, b, bv, _ = mapping(source["problem"])
        for query, answer in ((a, av), (b, bv)):
            result.append({"id": f"{source['id']}/query-{query}", "source_id": source["id"],
                           "problem": f"Map {a}={av}, {b}={bv}. Output for {query}?",
                           "answer": answer, "split": "train"})
    return result


def variant(anchor: dict, index: int) -> dict:
    """Move the same target between keys and presentation positions, not labels."""
    if anchor["split"] != "train" or index not in range(4):
        raise ValueError("invalid TRAIN variant")
    a, av, b, bv, query = mapping(anchor["problem"])
    if index & 1:
        av, bv = bv, av
        query = b if query == a else a
    if index & 2:
        a, av, b, bv = b, bv, a, av
    problem = f"Map {a}={av}, {b}={bv}. Output for {query}?"
    if {a: av, b: bv}[query] != anchor["answer"]:
        raise ValueError("contrastive target changed")
    return {**anchor, "id": f"{anchor['id']}/variant-{index}", "problem": problem}


def schedule(count: int, steps: int, batch_size: int, seed: int) -> list[list[tuple[int, int]]]:
    """Balanced shuffled passes; all four contrasts visited equally per anchor."""
    if min(count, steps, batch_size) < 1:
        raise ValueError("positive schedule dimensions required")
    rng = random.Random(seed)
    visits = [0] * count
    chosen = []
    while len(chosen) < steps * batch_size:
        cycle = list(range(count))
        rng.shuffle(cycle)
        for index in cycle:
            chosen.append((index, visits[index] % 4))
            visits[index] += 1
    chosen = chosen[:steps * batch_size]
    return [chosen[i:i + batch_size] for i in range(0, len(chosen), batch_size)]


def replay_batch(rows, rng, new_total: int, old_total: int):
    """Match the existing exercise trainer's exact cumulative 15% label quota."""
    required = math.ceil(new_total * .15 / .85) - old_total
    batches = []
    while required > 0:
        x, y = rows[rng.randrange(len(rows))]
        target = y.clone()
        positions = (target != 0).nonzero().flatten()
        take = min(required, len(positions))
        target[positions[take:]] = 0
        batches.append((x, target))
        required -= take
    return batches


def metrics(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "raw"}


def train_arm(method, origin, tokenizer, train, practice, diagnostic, plan, out,
              *, seed, max_seconds):
    options = LanguageOptions(experiment=True, model=origin["config"], seed=seed,
                              total_steps=len(plan), sequence_length=1024, batch_size=len(plan[0]),
                              device="cpu", stages=("F1-01",), max_runtime_seconds=max_seconds,
                              lesson_id=f"experimental/academy/contrastive-comparison/{method}")
    student = Student(options, tokenizer, origin=origin, optimizer_policy="reset")
    session = student.session
    if session.initial_hash != origin["weights_sha256"]:
        raise RuntimeError("arm did not inherit identical weights")
    new_rows = [[supervised(variant(row, v), tokenizer, 1024)
                 for v in range(4)] for row in practice]
    old_rows = [supervised(row, tokenizer, 1024) for row in train]
    parent = {"path": origin["_verified_path"], "sha256": origin["_verified_sha256"]}
    new_total = old_total = 0
    history = []
    rng = random.Random(seed + 1000)
    started = time.perf_counter()
    for step, selected in enumerate(plan, 1):
        if time.perf_counter() - started > max_seconds:
            raise RuntimeError("arm exceeded its registered runtime; no comparison verdict")
        rows = [new_rows[i][v if method == "contrastive" else 0] for i, v in selected]
        new_labels = sum(int((y != 0).sum()) for _, y in rows)
        target_hash = digest([y[y != 0].tolist() for _, y in rows])
        new_total += new_labels
        replay = replay_batch(old_rows, rng, new_total, old_total)
        old_labels = sum(int((y != 0).sum()) for _, y in replay)
        old_total += old_labels
        for group in session.optimizer.param_groups:
            group["lr"] = learning_rate(step, options)
        stats = session.update(_batch(rows + replay, len(plan[0])))
        if stats["labels"] != new_labels + old_labels:
            raise RuntimeError("label accounting mismatch")
        history.append({"step": step, **stats, "new_labels": new_labels,
                        "replay_labels": old_labels, "target_hash": target_hash,
                        "replay_hash": digest([y[y != 0].tolist() for _, y in replay])})
        if step % 50 == 0 or step == len(plan):
            print(f"{method} step {step}: loss={stats['loss']:.5f}; "
                  f"seconds={time.perf_counter() - started:.1f}", flush=True)
    seconds = time.perf_counter() - started
    sources = {"prior_train": digest(train), "practice": digest(practice), "schedule": digest(plan)}
    checkpoint = save(session.snapshot(step=len(plan), history=history, sources=sources,
                                       parent=parent), out / "candidate")
    restored = load(checkpoint, expected_sha256=file_sha256(checkpoint))
    if restored["weights_sha256"] == session.initial_hash:
        raise RuntimeError("no weight change")
    # Matched, public measurement only after the registered fixed-budget training.
    after = {"prior_train": assess(student, train),
             "fixed_practice": assess(student, practice),
             "diagnostic": assess(student, diagnostic)}
    report = {"method": method, "parent": parent, "initial_weights_sha256": session.initial_hash,
              "weights_sha256": restored["weights_sha256"],
              "tokenizer_sha256": tokenizer.sha256, "optimizer": "reset",
              "updates": len(plan), "new_labels": new_total, "replay_labels": old_total,
              "new_examples": sum(map(len, plan)), "training_seconds": seconds,
              "input_tokens": sum(h["input_tokens"] for h in history), "history": history,
              "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
              "after": after, "runtime": session.runtime.identity(), "official_promotion": False}
    atomic_json(report, out / "report.json")
    print(method, {k: metrics(v) for k, v in after.items()}, flush=True)
    return report


def paired_checks(repetition: dict, contrastive: dict) -> dict:
    for field in ("initial_weights_sha256", "tokenizer_sha256", "optimizer", "updates",
                  "new_labels", "replay_labels", "new_examples"):
        if repetition[field] != contrastive[field]:
            raise ValueError(f"unmatched comparison: {field}")
    fields = ("step", "labels", "new_labels", "replay_labels", "target_hash", "replay_hash")
    if len(repetition["history"]) != len(contrastive["history"]):
        raise ValueError("unmatched update history lengths")
    for a, b in zip(repetition["history"], contrastive["history"]):
        if any(a[k] != b[k] for k in fields):
            raise ValueError("unmatched per-update targets or token budgets")
    return {"identical_parent_weights": True, "identical_frozen_tokenizer": True,
            "matched_per_step_targets_updates_and_replay": True,
            "input_tokens_and_wall_time_matched": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=600)
    args = parser.parse_args()
    if args.out.exists() or min(args.steps, args.batch_size) < 1 or args.max_seconds <= 0:
        parser.error("unused output and positive budgets required")
    import json
    parent_report = json.loads(args.parent_report.read_text(encoding="utf-8"))
    path = Path(parent_report["checkpoint"]).resolve()
    sha = parent_report["checkpoint_sha256"]
    origin = load(path, expected_sha256=sha)
    if origin["weights_sha256"] != parent_report["final_weights_sha256"]:
        raise ValueError("parent report/weights mismatch")
    if {k: v for k, v in origin["config"].items() if k != "profile"} != {
        k: v for k, v in asdict(LanguageConfig()).items() if k != "profile"
    }:
        raise ValueError("comparison requires the unchanged full V2 architecture")
    origin.update(_verified_path=str(path), _verified_sha256=sha)
    tokenizer = tokenizer_from_state(origin)
    train, diagnostic, receipts = dataset()
    practice = anchors(train)
    public_prompts = {r["problem"] for r in diagnostic}
    contrasts = [variant(row, v) for row in practice for v in range(4)]
    if public_prompts & {r["problem"] for r in contrasts}:
        raise ValueError("diagnostic prompt leaked into generated TRAIN")
    plan = schedule(len(practice), args.steps, args.batch_size, args.seed)
    args.out.mkdir(parents=True)
    contract = {
        "schema": "mentra-academy-mapping-comparison-v1", "parent": {"path": str(path), "sha256": sha},
        "parent_status": "failed experimental pilot candidate; not an accepted Academy student",
        "model": origin["config"], "tokenizer_sha256": tokenizer.sha256, "seed": args.seed,
        "steps_per_arm": args.steps, "new_examples_per_update": args.batch_size,
        "runtime_limit_per_arm": args.max_seconds, "optimizer_policy": "reset in both arms",
        "data_sources": receipts, "training_source_rows": len(train), "practice_anchors": len(practice),
        "contrast_variants": len(contrasts), "schedule_sha256": digest(plan),
        "arms": {"repetition": "Repeat fixed TRAIN-derived mappings, asking both keys.",
                 "contrastive": "Same target schedule; balance value swaps and mapping order."},
        "shared_enrichment": "Both keys supervised in BOTH arms; original 30-example bank is replayed.",
        "replay": "15% of cumulative supervised labels, ceiling rounding; identical prior TRAIN schedule.",
        "acceptance": {"diagnostic_accuracy": .90, "paired_accuracy": .90,
                       "prior_train_accuracy": .95, "max_retention_drop": .05,
                       "minimum_diagnostic_gain_over_repetition": .125},
        "limitations": ["One paired seed; exploratory, not proof of broad method superiority.",
                        "Known public diagnostics are not sealed confirmation or training labels.",
                        "Same updates and targets, not same input tokens or wall time.",
                        "Control includes both keys to avoid confounding extra target coverage.",
                        "No architecture change, tokenizer refit, checkpoint promotion or Colab use."],
    }
    atomic_json(contract, args.out / "contract.json")
    print(f"Registered {args.steps} updates per arm from {sha}; same target/replay schedules.", flush=True)
    baseline_student = Student(LanguageOptions(experiment=True, model=origin["config"], device="cpu"),
                               tokenizer, origin=origin)
    before = {"prior_train": assess(baseline_student, train),
              "diagnostic": assess(baseline_student, diagnostic)}
    atomic_json(before, args.out / "before.json")
    del baseline_student
    reports = {}
    for method in ("repetition", "contrastive"):
        reports[method] = train_arm(method, origin, tokenizer, train, practice, diagnostic,
                                    plan, args.out / method, seed=args.seed,
                                    max_seconds=args.max_seconds)
    checks = paired_checks(reports["repetition"], reports["contrastive"])
    if file_sha256(path) != sha:
        raise RuntimeError("parent changed")
    gates = contract["acceptance"]
    treatment = reports["contrastive"]["after"]
    gain = (treatment["diagnostic"]["accuracy"]
            - reports["repetition"]["after"]["diagnostic"]["accuracy"])
    passed = (treatment["diagnostic"]["accuracy"] >= gates["diagnostic_accuracy"]
              and treatment["diagnostic"]["paired_accuracy"] >= gates["paired_accuracy"]
              and treatment["prior_train"]["accuracy"] >= gates["prior_train_accuracy"]
              and before["prior_train"]["accuracy"] - treatment["prior_train"]["accuracy"]
              <= gates["max_retention_drop"]
              and gain >= gates["minimum_diagnostic_gain_over_repetition"])
    summary = {"contract": contract, "before": {k: metrics(v) for k, v in before.items()},
               "paired_checks": checks, "development_criteria_met": passed,
               "diagnostic_gain_over_repetition": gain, "official_promotion": False,
               "parent_unchanged": True,
               "arms": {method: {**{k: v for k, v in report.items() if k not in ("history", "after")},
                                  "after": {k: metrics(v) for k, v in report["after"].items()}}
                        for method, report in reports.items()}}
    atomic_json(summary, args.out / "comparison.json")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
