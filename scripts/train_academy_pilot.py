"""Fresh, owner-authorized Academy development pilot using the fixed V2 shape.

No accepted checkpoint is changed. Public diagnostics never supply gradients.
Run: python scripts/train_academy_pilot.py --out runs/fresh-academy
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import re
import time

import torch

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import atomic_json, save, weights_digest
from mentra.inference.student import Student, problem_prompt
from mentra.modeling.language import LanguageConfig
from mentra.tokenization.bpe import ByteBPE, digest
from mentra.training.exercises import _batch
from mentra.training.language import LanguageOptions, learning_rate

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data/curricula/attempt_first_v1"
CORPUS = ROOT / "data/curricula/english/academy_native_v05/documents.jsonl"
BANKS = ("train_guided.jsonl", "train_independent.jsonl",
         "expansion_foundations_train.jsonl")
PATTERN = re.compile(r"^Map ([^=,]+)=([^,]+),\s*([^=,]+)=([^.]+)\.\s*Output for (.+)\?$")


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def mapping(problem: str) -> tuple[str, str, str, str, str]:
    match = PATTERN.fullmatch(problem)
    if not match:
        raise ValueError(f"unsupported prompt: {problem!r}")
    a, av, b, bv, query = (part.strip() for part in match.groups())
    if a == b or query not in (a, b) or av == bv:
        raise ValueError("ambiguous or non-discriminating mapping")
    return a, av, b, bv, query


def checked(row: dict, split: str) -> dict:
    if row["lesson_id"] != "F1-01":
        raise ValueError("wrong lesson")
    if split == "train" and row.get("split") != "train":
        raise ValueError("only TRAIN may be supervised")
    problem = row["student_first_attempt"]["prompt"]
    answer = row["teacher_only"]["expected_answer"]
    a, av, b, bv, query = mapping(problem)
    if answer != {a: av, b: bv}[query]:
        raise ValueError(f"incorrect Academy label: {row['id']}")
    return {"id": row["id"], "problem": problem, "answer": answer, "split": split}


def dataset() -> tuple[list[dict], list[dict], dict]:
    train = []
    receipts = {}
    for bank in BANKS:
        path = PACK / bank
        receipts[str(path.relative_to(ROOT))] = file_sha256(path)
        train.extend(checked(row, "train") for row in read_rows(path)
                     if row.get("lesson_id") == "F1-01")
    path = PACK / "expansion_foundations_public_diagnostic.jsonl"
    receipts[str(path.relative_to(ROOT))] = file_sha256(path)
    public = [checked(row, "public_diagnostic") for row in read_rows(path)
              if row.get("lesson_id") == "F1-01"]
    diagnostic = []
    for row in public:
        a, av, b, bv, _ = mapping(row["problem"])
        # Each source gets both queries and a value-swapped counterfactual.
        # Answer-frequency and fixed query-position shortcuts cannot pass.
        for swapped, (left, right) in enumerate(((av, bv), (bv, av))):
            for query in (a, b):
                diagnostic.append({
                    "id": f"{row['id']}/swap-{swapped}/query-{query}",
                    "problem": f"Map {a}={left}, {b}={right}. Output for {query}?",
                    "answer": {a: left, b: right}[query],
                    "split": "public_diagnostic",
                    "pair": f"{row['id']}/swap-{swapped}",
                })
    if not train or not diagnostic:
        raise ValueError("missing data")
    train_prompts = {row["problem"] for row in train}
    if len(train_prompts) != len(train):
        raise ValueError("duplicate TRAIN prompts")
    if train_prompts & {row["problem"] for row in diagnostic}:
        raise ValueError("TRAIN/diagnostic prompt overlap")
    if len({row["problem"] for row in diagnostic}) != len(diagnostic):
        raise ValueError("duplicate diagnostic prompts")
    return train, diagnostic, receipts


def supervised(row: dict, tokenizer: ByteBPE, context: int):
    if row["split"] != "train":
        raise ValueError("public diagnostic supervision is prohibited")
    prompt = [1, *tokenizer.encode(problem_prompt(row["problem"]))]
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seconds", type=float, default=600)
    args = parser.parse_args()
    if args.out.exists() or args.steps < 1 or args.batch_size < 1 or args.max_seconds <= 0:
        parser.error("require unused output directory and positive budgets")
    train, diagnostic, receipts = dataset()
    args.out.mkdir(parents=True)
    contract = {
        "schema": "mentra-fresh-academy-pilot-v1",
        "authorization": "Owner explicitly requested a fresh experimental student using Academy material.",
        "scope": "Development only; draft exercise flags unchanged; no official promotion.",
        "model": asdict(LanguageConfig()), "seed": 42,
        "steps": args.steps, "batch_size": args.batch_size, "max_seconds": args.max_seconds,
        "objective": "Answer and EOS cross entropy; prompt masked; unaided corrected practice.",
        "optimizer": "Fresh AdamW, LR 3e-4 with 2% warmup and cosine decay.",
        "replay": "First lesson has no previous lesson; 15% required for later continuation.",
        "train_count": len(train), "public_diagnostic_count": len(diagnostic),
        "acceptance": {"train_accuracy": .95, "diagnostic_accuracy": .90, "paired_accuracy": .90},
        "sources": receipts,
        "limitations": [
            "Public diagnostic, not sealed confirmation; no claim of broad understanding.",
            "Known answer vocabulary and shared task template; new keys and counterfactual mappings.",
            "One seed and one bounded budget cannot establish impossibility or architecture sufficiency.",
        ],
    }
    atomic_json(contract, args.out / "contract.json")
    print("Registered fresh full-shape V2 pilot; fitting TRAIN-only tokenizer.", flush=True)
    documents = [r for r in read_rows(CORPUS)
                 if r["split"] == "train" and r.get("approved") is True]
    tokenizer = ByteBPE.fit(documents, vocab_size=4096)
    tokenizer.save(args.out / "tokenizer.json")
    atomic_json({"corpus_sha256": file_sha256(CORPUS), "tokenizer_sha256": tokenizer.sha256,
                 "sources": tokenizer.sources, "frozen": True}, args.out / "tokenizer-receipt.json")
    options = LanguageOptions(experiment=True, model=asdict(LanguageConfig()),
                              total_steps=args.steps, batch_size=args.batch_size,
                              sequence_length=1024, device="cpu", seed=42,
                              lesson_id="experimental/academy/input-dependent-mapping",
                              stages=("F1-01",), max_runtime_seconds=args.max_seconds)
    student = Student(options, tokenizer)
    session = student.session
    sources = {"exercise_banks": receipts, "train": digest(train), "diagnostic": digest(diagnostic)}
    root = save(session.snapshot(step=0, history=[], sources=sources), args.out / "initial")
    parent = {"path": str(root.resolve()), "sha256": file_sha256(root)}
    print(f"Fresh student: {student.model.parameter_count():,} parameters; tokenizer frozen.", flush=True)
    before = {"train": assess(student, train), "diagnostic": assess(student, diagnostic)}
    atomic_json(before, args.out / "before.json")
    rows = [supervised(row, tokenizer, 1024) for row in train]
    history = []
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        if time.perf_counter() - started > args.max_seconds:
            raise RuntimeError("training time budget exceeded; no learning verdict")
        selected = torch.randint(len(rows), (args.batch_size,), generator=session.rng).tolist()
        for group in session.optimizer.param_groups:
            group["lr"] = learning_rate(step, options)
        stats = session.update(_batch([rows[i] for i in selected], args.batch_size))
        history.append({"step": step, **stats})
        if step % 50 == 0 or step == args.steps:
            print(f"step {step}/{args.steps}: loss={stats['loss']:.4f}; "
                  f"seconds={time.perf_counter() - started:.1f}", flush=True)
    seconds = time.perf_counter() - started
    checkpoint = save(session.snapshot(step=args.steps, history=history, sources=sources,
                                       parent=parent), args.out / "candidate")
    after = {"train": assess(student, train), "diagnostic": assess(student, diagnostic)}
    gates = contract["acceptance"]
    passed = (after["train"]["accuracy"] >= gates["train_accuracy"]
              and after["diagnostic"]["accuracy"] >= gates["diagnostic_accuracy"]
              and after["diagnostic"]["paired_accuracy"] >= gates["paired_accuracy"])
    if weights_digest(student.model) == session.initial_hash:
        raise RuntimeError("no weight changes")
    report = {"contract": contract, "before": before, "after": after,
              "development_criteria_met": passed, "official_promotion": False,
              "training_seconds": seconds, "supervised_labels": session.tokens,
              "input_tokens": sum(r["input_tokens"] for r in history),
              "loss_history": history, "parameters": student.model.parameter_count(),
              "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
              "initial_weights_sha256": session.initial_hash,
              "final_weights_sha256": weights_digest(student.model),
              "parent": parent, "runtime": session.runtime.identity()}
    atomic_json(report, args.out / "report.json")
    print(json.dumps({"criteria_met": passed, "train": after["train"]["accuracy"],
                      "diagnostic": after["diagnostic"]["accuracy"],
                      "paired": after["diagnostic"]["paired_accuracy"],
                      "report": str(args.out / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
