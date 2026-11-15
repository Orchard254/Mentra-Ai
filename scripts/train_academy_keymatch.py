"""Academy development lesson: key matching in a two-key mapping.

Prerequisite: the contrastive remediation candidate. No accepted checkpoint is moved.
Fresh AdamW, 15% rehearsal of the original 30 examples, public diagnostics never in gradients.
Run: python scripts/train_academy_keymatch.py --parent-report runs/academy-balanced-comparison/contrastive/report.json --out runs/academy-keymatch
"""
from __future__ import annotations

import argparse
from collections import Counter

import json
from pathlib import Path
import random
import re
import time

import torch

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import atomic_json, load, save, tokenizer_from_state
from mentra.inference.student import Student

from mentra.tokenization.bpe import ByteBPE, digest
from mentra.training.exercises import _batch
from mentra.training.language import LanguageOptions, learning_rate

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data/curricula/attempt_first_v1"
BANKS = ("train_guided.jsonl", "train_independent.jsonl",
         "expansion_foundations_train.jsonl")
PATTERN = re.compile(r"^Map ([^=,]+)=([^,]+),\s*([^=,]+)=([^.]+)\.\s*(?:Output for|Which key matches the query)\s+(.+)\?$")


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def mapping(problem: str) -> tuple[str, str, str, str, str]:
    match = PATTERN.fullmatch(problem)
    if not match:
        raise ValueError(f"unsupported prompt: {problem!r}")
    a, av, b, bv, query = (part.strip() for part in match.groups())
    if a == b or query not in (a, b):
        raise ValueError("ambiguous or non-discriminating mapping")
    return a, av, b, bv, query


def train_items() -> tuple[list[dict], dict]:
    """Original 30 TRAIN items for 15% rehearsal."""
    train = []
    receipts = {}
    for bank in BANKS:
        path = PACK / bank
        receipts[str(path.relative_to(ROOT))] = file_sha256(path)
        for row in read_rows(path):
            if row.get("lesson_id") != "F1-01":
                continue
            problem = row["student_first_attempt"]["prompt"]
            answer = row["teacher_only"]["expected_answer"]
            a, av, b, bv, query = mapping(problem)
            if answer != {a: av, b: bv}[query]:
                raise ValueError(f"incorrect Academy label: {row['id']}")
            train.append({"id": row["id"], "problem": problem, "answer": answer, "split": "train"})
    return train, receipts


def keymatch_items(seed: int) -> list[dict]:
    """20 new TRAIN exercises: only identify which key equals the query, no values."""
    rng = random.Random(seed)
    items = []
    for index in range(20):
        left = f"k{index}a{rng.randint(1000,9999)}"
        right = f"k{index}b{rng.randint(1000,9999)}"
        query = left if rng.randint(0, 1) == 0 else right
        problem = f"Map {left}=placeholder, {right}=placeholder. Which key matches the query {query}?"
        answer = query
        items.append({"id": f"keymatch-train-{index:03d}", "problem": problem, "answer": answer,
                      "split": "train", "family": "key-matching"})
    return items


def keymatch_diagnostics() -> list[dict]:
    """16 public diagnostic: query both keys; swap their positions; constant answer scores 0.5."""
    diagnostic = []
    for index in range(8):
        left = f"diag{index}a"
        right = f"diag{index}b"
        for query in (left, right):
            for swapped in (False, True):
                first, second = (right, left) if swapped else (left, right)
                problem = f"Map {first}=placeholder, {second}=placeholder. Which key matches the query {query}?"
                diagnostic.append({"id": f"keymatch-diag-{index:02d}-swap-{int(swapped)}-{query}",
                                   "problem": problem, "answer": query, "split": "public_diagnostic",
                                   "pair": f"keymatch-diag-{index:02d}-swap-{int(swapped)}",
                                   "family": "key-matching"})
    return diagnostic


def supervised(row: dict, tokenizer: ByteBPE, context: int):
    if row["split"] != "train":
        raise ValueError("public diagnostic supervision is prohibited")
    prompt = [1, *tokenizer.encode(row["problem"])]
    answer = [*tokenizer.encode(row["answer"]), 2]
    if len(prompt) + len(answer) - 1 > context:
        raise ValueError("example exceeds context")
    return (torch.tensor((prompt + answer)[:-1], dtype=torch.long),
            torch.tensor([0] * (len(prompt) - 1) + answer, dtype=torch.long))


def assess(student: Student, rows: list[dict]) -> dict:
    raw = []
    for row in rows:
        response = student.respond(row["problem"], limit=16)
        raw.append({**row, "response": response,
                    "correct": response["terminated"]
                    and response["continuation"] == row["answer"]})
    pairs = {}
    for row in raw:
        if "pair" in row:
            pairs.setdefault(row["pair"], []).append(row["correct"])
    return {"count": len(raw), "accuracy": sum(r["correct"] for r in raw) / len(raw),
            "terminated": sum(r["response"]["terminated"] for r in raw),
            "distinct_outputs": len({r["response"]["continuation"] for r in raw}),
            "constant_answer_baseline": max(Counter(r["answer"] for r in raw).values()) / len(raw),
            "paired_accuracy": (sum(all(v) for v in pairs.values()) / len(pairs)
                                if pairs else None),
            "raw": raw}


def replay_batch(rows, rng, new_total: int, old_total: int):
    import math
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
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
    if origin["weights_sha256"] != parent_report["weights_sha256"]:
        raise ValueError("parent report/weights mismatch")
    origin.update(_verified_path=str(path), _verified_sha256=sha)
    tokenizer = tokenizer_from_state(origin)
    if tokenizer.sha256 != parent_report["tokenizer_sha256"]:
        raise ValueError("tokenizer hash mismatch")

    train_30, receipts = train_items()
    keymatch_train = keymatch_items(args.seed)
    diagnostic = keymatch_diagnostics()
    public_prompts = {r["problem"] for r in diagnostic}
    if public_prompts & {r["problem"] for r in keymatch_train}:
        raise ValueError("diagnostic leaked into TRAIN")

    args.out.mkdir(parents=True)
    contract = {
        "schema": "mentra-academy-keymatch-v1", "parent": {"path": str(path), "sha256": sha},
        "parent_status": "contrastive remediation candidate; not an accepted Academy student",
        "model": origin["config"], "tokenizer_sha256": tokenizer.sha256, "seed": args.seed,
        "steps": args.steps, "batch_size": args.batch_size, "optimizer": "reset",
        "max_seconds": args.max_seconds, "replay_fraction": 0.15,
        "prior_train_items": len(train_30), "keymatch_train_items": len(keymatch_train),
        "public_diagnostic_items": len(diagnostic),
        "acceptance": {"train_accuracy": .95, "diagnostic_accuracy": .90, "paired_accuracy": .90,
                       "prior_retention": .95, "max_retention_drop": .05},
        "sources": receipts, "limitations": [
            "Development only; draft material; public diagnostics are not sealed confirmation.",
            "One seed, one bounded budget; no architecture change; no Colab use.",
            "Success here is a prerequisite for value-copying then combined lookup."]},
    atomic_json(contract, args.out / "contract.json")
    print(f"Registered keymatch lesson from {sha}; steps={args.steps}", flush=True)

    options = LanguageOptions(experiment=True, model=origin["config"], seed=args.seed,
                              total_steps=args.steps, sequence_length=1024, batch_size=args.batch_size,
                              device="cpu", stages=("F1-01",), max_runtime_seconds=args.max_seconds,
                              lesson_id="experimental/academy/keymatch")
    student = Student(options, tokenizer, origin=origin, optimizer_policy="reset")
    session = student.session
    if session.initial_hash != origin["weights_sha256"]:
        raise RuntimeError("did not inherit identical weights")

    prior_rows = [supervised(row, tokenizer, 1024) for row in train_30]
    km_rows = [supervised(row, tokenizer, 1024) for row in keymatch_train]
    parent = {"path": str(path), "sha256": sha}
    new_total = old_total = 0
    history = []
    rng = random.Random(args.seed + 1000)
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        if time.perf_counter() - started > args.max_seconds:
            raise RuntimeError("training time budget exceeded")
        # Interleave prior and keymatch equally per update
        selected = rng.sample(range(len(km_rows)), min(args.batch_size, len(km_rows)))
        rows = [km_rows[i] for i in selected]
        new_labels = sum(int((y != 0).sum()) for _, y in rows)
        target_hash = digest([y[y != 0].tolist() for _, y in rows])
        new_total += new_labels
        replay = replay_batch(prior_rows, rng, new_total, old_total)
        old_labels = sum(int((y != 0).sum()) for _, y in replay)
        old_total += old_labels
        for group in session.optimizer.param_groups:
            group["lr"] = learning_rate(step, options)
        stats = session.update(_batch(rows + replay, args.batch_size))
        if stats["labels"] != new_labels + old_labels:
            raise RuntimeError("label accounting mismatch")
        history.append({"step": step, **stats, "new_labels": new_labels,
                        "replay_labels": old_labels, "target_hash": target_hash,
                        "replay_hash": digest([y[y != 0].tolist() for _, y in replay])})
        if step % 50 == 0 or step == args.steps:
            print(f"keymatch step {step}: loss={stats['loss']:.5f}; "
                  f"seconds={time.perf_counter() - started:.1f}", flush=True)
    seconds = time.perf_counter() - started
    sources = {"prior_train": digest(train_30), "keymatch_train": digest(keymatch_train)}
    checkpoint = save(session.snapshot(step=args.steps, history=history, sources=sources,
                                       parent=parent), args.out / "candidate")
    restored = load(checkpoint, expected_sha256=file_sha256(checkpoint))
    if restored["weights_sha256"] == session.initial_hash:
        raise RuntimeError("no weight change")
    before = {"prior_train": assess(student, train_30), "diagnostic": assess(student, diagnostic)}
    after = {"prior_train": assess(student, train_30), "keymatch_train": assess(student, keymatch_train),
             "diagnostic": assess(student, diagnostic)}
    gates = contract["acceptance"]
    passed = (after["keymatch_train"]["accuracy"] >= gates["train_accuracy"]
              and after["diagnostic"]["accuracy"] >= gates["diagnostic_accuracy"]
              and after["diagnostic"]["paired_accuracy"] >= gates["paired_accuracy"]
              and after["prior_train"]["accuracy"] >= gates["prior_retention"]
              and before["prior_train"]["accuracy"] - after["prior_train"]["accuracy"]
              <= gates["max_retention_drop"])
    report = {"contract": contract, "before": before, "after": after,
              "development_criteria_met": passed, "official_promotion": False,
              "training_seconds": seconds, "supervised_labels": session.tokens,
              "input_tokens": sum(h["input_tokens"] for h in history),
              "loss_history": history, "parameters": student.model.parameter_count(),
              "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
              "initial_weights_sha256": session.initial_hash,
              "final_weights_sha256": restored["weights_sha256"],
              "parent": parent, "runtime": session.runtime.identity()}
    atomic_json(report, args.out / "report.json")
    print(json.dumps({"criteria_met": passed, "prior_train": after["prior_train"]["accuracy"],
                      "keymatch_train": after["keymatch_train"]["accuracy"],
                      "diagnostic": after["diagnostic"]["accuracy"],
                      "paired": after["diagnostic"]["paired_accuracy"],
                      "report": str(args.out / "report.json")}), flush=True)


if __name__ == "__main__":
    main()