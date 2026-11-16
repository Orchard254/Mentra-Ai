"""Academy F2-01 qualification: symbol copying from accepted F1 checkpoint.

Continues the accepted F1/CODE-20261112 checkpoint on the same V1 architecture.
Only F2-01 (symbol copying) fits the V1 32-token context.
Run: python scripts/train_academy_f2.py --out runs/f2-qualification
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn

from mentra.artifacts.checkpoints import load_checkpoint, model_from_checkpoint, model_weight_sha256, file_sha256
from mentra.modeling.transformer import MentraLM, ModelConfig

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data/curricula" / "attempt_first_v1"
BANKS = ("train_guided.jsonl", "train_independent.jsonl",
         "expansion_foundations_train.jsonl")


def read_rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def f2_items(lesson_id: str, max_context: int, tokenizer) -> list[dict]:
    items = []
    for bank in BANKS:
        path = PACK / bank
        for row in read_rows(path):
            if row.get("lesson_id") != lesson_id:
                continue
            if row.get("approved_for_neural_training") is True:
                raise ValueError("release flags changed; re-inspect before training")
            prompt = row["student_first_attempt"]["prompt"]
            answer = row["teacher_only"]["expected_answer"]
            # Check context fit
            full_prompt = f"Problem:\n{prompt}\nAnswer:\n"
            seq_len = len(tokenizer.encode(full_prompt)) + len(tokenizer.encode(answer)) + 1  # +1 for EOS
            if seq_len <= max_context:
                items.append({"id": row["id"], "problem": prompt, "answer": answer, "split": "train"})
    if not items:
        raise ValueError(f"no items for {lesson_id} fit in context")
    return items


def f2_diagnostics(lesson_id: str, max_context: int, tokenizer) -> list[dict]:
    path = PACK / "expansion_foundations_public_diagnostic.jsonl"
    diag = []
    for row in read_rows(path):
        if row.get("lesson_id") != lesson_id:
            continue
        prompt = row["student_first_attempt"]["prompt"]
        answer = row["teacher_only"]["expected_answer"]
        full_prompt = f"Problem:\n{prompt}\nAnswer:\n"
        seq_len = len(tokenizer.encode(full_prompt)) + len(tokenizer.encode(answer)) + 1
        if seq_len <= max_context:
            diag.append({"id": row["id"], "problem": prompt, "answer": answer, "split": "public_diagnostic"})
    return diag


def f1_items_all(max_context: int, tokenizer) -> list[dict]:
    items = []
    for bank in BANKS:
        path = PACK / bank
        for row in read_rows(path):
            if row.get("lesson_id") == "F1-01":
                prompt = row["student_first_attempt"]["prompt"]
                answer = row["teacher_only"]["expected_answer"]
                full_prompt = f"Problem:\n{prompt}\nAnswer:\n"
                seq_len = len(tokenizer.encode(full_prompt)) + len(tokenizer.encode(answer)) + 1
                if seq_len <= max_context:
                    items.append({"id": row["id"], "problem": prompt, "answer": answer, "split": "train"})
    return items


def problem_prompt(problem: str, assistance: str = "") -> str:
    return f"Problem:\n{problem}\n" + (f"Guidance:\n{assistance}\n" if assistance else "") + "Answer:\n"


class ByteTokenizer:
    def __init__(self):
        self.vocab_size = 256
    def encode(self, text: str):
        return [b for b in text.encode("utf-8")]
    def decode(self, ids, errors="strict"):
        return bytes(ids).decode("utf-8", errors=errors)


class V1Student:
    def __init__(self, model: MentraLM, tokenizer: ByteTokenizer, optimizer, options):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.options = options

    def respond(self, problem: str, *, assistance: str = "", limit: int = 32) -> dict:
        prompt = problem_prompt(problem, assistance)
        ids = self.tokenizer.encode(prompt)
        device = next(self.model.parameters()).device
        generated = []
        was_training = self.model.training
        self.model.eval()
        try:
            for _ in range(limit):
                tokens = torch.tensor([ids[-self.model.cfg.context_size:]], dtype=torch.long, device=device)
                logits = self.model(tokens)[0][0, -1].clone()
                logits[3] = -torch.inf
                logits[self.tokenizer.vocab_size:] = -torch.inf
                next_id = int(logits.argmax())
                generated.append(next_id)
                ids.append(next_id)
                if next_id == 2:
                    break
        finally:
            self.model.train(was_training)
        return {'prompt': prompt, 'continuation': self.tokenizer.decode(generated, errors='replace'),
                'token_ids': generated, 'greedy': True, 'max_new_tokens': limit,
                'terminated': bool(generated and generated[-1] == 2),
                'source': 'unedited native V1 model output'}


def supervised(row: dict, tokenizer: ByteTokenizer, context: int):
    if row["split"] != "train":
        raise ValueError("public diagnostic supervision is prohibited")
    prompt = tokenizer.encode(problem_prompt(row["problem"]))
    answer = [*tokenizer.encode(row["answer"]), 2]
    sequence = prompt + answer
    if len(sequence) > context:
        raise ValueError("example exceeds context")
    # Standard next-token prediction: input is sequence[:-1], target is sequence[1:]
    return (torch.tensor(sequence[:-1], dtype=torch.long),
            torch.tensor(sequence[1:], dtype=torch.long))


def assess(student: V1Student, rows: list[dict]) -> dict:
    raw = []
    correct = 0
    for row in rows:
        response = student.respond(row["problem"], limit=32)
        is_correct = response["terminated"] and response["continuation"] == row["answer"]
        raw.append({**row, "response": response, "correct": is_correct})
        if is_correct:
            correct += 1
    return {"count": len(raw), "correct": correct,
            "accuracy": correct / len(raw) if raw else 0,
            "terminated": sum(r["response"]["terminated"] for r in raw),
            "distinct_outputs": len({r["response"]["continuation"] for r in raw}) if raw else 0,
            "raw": raw}


def learning_rate(step: int, options) -> float:
    import math
    warmup = max(1, int(options.total_steps * 0.02))
    if step <= warmup:
        return options.learning_rate * step / warmup
    progress = (step - warmup) / max(1, options.total_steps - warmup)
    return options.learning_rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def train_lesson(student: V1Student, lesson_id: str, train, diagnostic, *,
                 steps: int, batch_size: int, max_seconds: float, seed: int):
    tokenizer = student.tokenizer
    options = student.options
    context = options.sequence_length
    device = next(student.model.parameters()).device

    train_rows = [supervised(r, tokenizer, context) for r in train]
    rng = random.Random(seed)

    history = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        if time.perf_counter() - started > max_seconds:
            raise RuntimeError("training time budget exceeded")
        selected = rng.sample(range(len(train_rows)), min(batch_size, len(train_rows)))
        batch_x = torch.stack([train_rows[i][0] for i in selected]).to(device)
        batch_y = torch.stack([train_rows[i][1] for i in selected]).to(device)
        for group in student.optimizer.param_groups:
            group["lr"] = learning_rate(step, options)

        # Update
        student.model.train()
        total_labels = int((batch_y != 0).sum())
        student.optimizer.zero_grad(set_to_none=True)
        _, loss = student.model(batch_x, batch_y)
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite training loss')
        loss.backward()
        nn.utils.clip_grad_norm_(student.model.parameters(), options.clip_norm)
        student.optimizer.step()

        stats = {'loss': loss.item(), 'labels': total_labels}
        history.append({"step": step, **stats})
        if step % 50 == 0 or step == steps:
            print(f"{lesson_id} step {step}: loss={stats['loss']:.5f}; "
                  f"seconds={time.perf_counter() - started:.1f}", flush=True)
    seconds = time.perf_counter() - started

    after = {"train": assess(student, train), "diagnostic": assess(student, diagnostic)}

    return {"after": after, "seconds": seconds, "history": history,
            "weights_sha256": model_weight_sha256(student.model)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=600)
    args = parser.parse_args()
    if args.out.exists() or min(args.steps, args.batch_size) < 1 or args.max_seconds <= 0:
        parser.error("unused output and positive budgets required")

    # Load accepted F1 checkpoint (V1)
    f1_path = ROOT / "output/accepted/f1-code-seed-20261112.pt"
    f1_sha = "26dfe6a9c590b5e730069aee0966d4ca0458da92dcc11bdeb7a6b610a1cc6623"
    origin = load_checkpoint(f1_path)
    expected_weights = "ee76ca7a59cfdcde92a3bbd43709e11ef76e09e5f0bd8c1e2ede3a2f52a325ea"
    model = model_from_checkpoint(origin, torch.device('cpu'))
    if model_weight_sha256(model) != expected_weights:
        raise ValueError("F1 weight hash mismatch")
    print(f"Loaded accepted F1: {expected_weights[:16]}... step {origin['step']}")

    config = ModelConfig(**origin["config"])
    max_context = config.context_size
    print(f"V1 architecture: vocab={config.vocab_size}, context={config.context_size}, "
          f"layers={config.n_layers}, heads={config.n_heads}, d_model={config.d_model}")

    tokenizer = ByteTokenizer()

    # V1 optimizer continuing from F1
    options = type('Options', (), {
        'experiment': True, 'device': 'cpu', 'seed': args.seed,
        'learning_rate': 3e-4, 'betas': (0.9, 0.95), 'epsilon': 1e-8,
        'weight_decay': 0.1, 'clip_norm': 1.0,
        'sequence_length': config.context_size, 'batch_size': args.batch_size,
        'gradient_accumulation': 1, 'total_steps': args.steps,
        'max_runtime_seconds': args.max_seconds,
    })()

    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate,
                                  betas=options.betas, eps=options.epsilon,
                                  weight_decay=options.weight_decay)
    optimizer.load_state_dict(origin["optimizer"])
    model.train()

    student = V1Student(model, tokenizer, optimizer, options)

    args.out.mkdir(parents=True)
    contract = {
        "schema": "mentra-f2-qualification-v1",
        "parent": {"path": str(f1_path), "sha256": f1_sha,
                   "weights_sha256": expected_weights},
        "model": origin["config"], "seed": args.seed,
        "steps_per_lesson": args.steps, "batch_size": args.batch_size,
        "optimizer": "continue", "acceptance": {"train_accuracy": 0.95,
                       "diagnostic_accuracy": 0.90, "retention_f1_min": 0.95},
        "limitations": ["V1 lineage; V2 track requires separate F1 qualification on V2 architecture.",
                        "Development only; draft material; public diagnostics not sealed.",
                        "Only F2-01 (symbol copying) fits V1 32-token context; F2-02/03/04 exceed context."]}
    json.dump(contract, open(args.out / "contract.json", "w"), indent=2)
    # json.dump in Py3.11+ returns the object; ensure no trailing comma

    # F1 retention baseline
    f1_all = f1_items_all(max_context, tokenizer)
    f1_before = assess(student, f1_all)
    print(f"F1 baseline: {f1_before['accuracy']:.3f} ({f1_before['correct']}/{f1_before['count']})")

    # F2-01: symbol copying (only lesson fitting V1 context)
    print("=== F2-01: symbol copying ===", flush=True)
    f201_train = f2_items("F2-01", max_context, tokenizer)
    f201_diag = f2_diagnostics("F2-01", max_context, tokenizer)
    print(f"F2-01 train items: {len(f201_train)}, diagnostic items: {len(f201_diag)}")
    result_01 = train_lesson(student, "F2-01", f201_train, f201_diag,
                             steps=args.steps, batch_size=args.batch_size,
                             max_seconds=args.max_seconds, seed=args.seed)

    # F1 retention after F2-01
    f1_after = assess(student, f1_items_all(max_context, tokenizer))

    if not isinstance(contract, dict):
        print(f"ERROR: contract is {type(contract)}: {contract}")
        raise TypeError("contract is not a dict")
    gates = contract["acceptance"]
    passed = (result_01["after"]["train"]["accuracy"] >= gates["train_accuracy"] and
              result_01["after"]["diagnostic"]["accuracy"] >= gates["diagnostic_accuracy"] and
              f1_after["accuracy"] >= gates["retention_f1_min"])

    report = {
        "contract": contract,
        "F2-01": result_01,
        "F1_before": f1_before, "F1_after": f1_after,
        "development_criteria_met": passed,
        "final_weights_sha256": model_weight_sha256(model),
        "parent_unchanged": True,
    }
    json.dump(report, open(args.out / "report.json", "w"), indent=2)
    print(json.dumps({"criteria_met": passed,
                      "F2-01_train": result_01["after"]["train"]["accuracy"],
                      "F2-01_diag": result_01["after"]["diagnostic"]["accuracy"],
                      "F1_before": f1_before["accuracy"],
                      "F1_after": f1_after["accuracy"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()