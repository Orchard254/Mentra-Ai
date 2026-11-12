"""Colab-friendly development pilot: native MentraLM, fixed vs diagnosis-led arithmetic lessons.

Both student models are trained FROM SCRATCH from identical native weights. No teacher LLM,
external API, paid GPU or pretrained checkpoint is needed. An exact Python oracle supplies
arithmetic answers. This pilot tests a teaching strategy, not general intelligence.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from mentra.model import MentraLM, ModelConfig
from mentra.tokenizer import ByteTokenizer

TK = ByteTokenizer()
CATEGORY = ("no_carry", "carry")


def skill_category(pair: tuple[int, int]) -> str:
    return "carry" if sum(pair) >= 10 else "no_carry"


def split_pairs(seed: int) -> dict[str, list[tuple[int, int]]]:
    """Disjoint *unordered* pairs: training 60%, diagnostic ~15%, validation ~13%, test rest.

    Reverse-order pairs are always in the same partition, preventing commutative leakage.
    """
    rng = random.Random(seed)
    splits: dict[str, list[tuple[int, int]]] = {x: [] for x in ("train", "diagnostic", "val", "test")}
    for category in CATEGORY:
        pairs = [(a, b) for a in range(10) for b in range(a, 10) if skill_category((a, b)) == category]
        rng.shuffle(pairs)
        n = len(pairs)
        ntrain, ndiag, nval = int(0.6 * n), max(2, round(0.15 * n)), max(2, round(0.13 * n))
        splits["train"].extend(pairs[:ntrain])
        splits["diagnostic"].extend(pairs[ntrain:ntrain + ndiag])
        splits["val"].extend(pairs[ntrain + ndiag:ntrain + ndiag + nval])
        splits["test"].extend(pairs[ntrain + ndiag + nval:])
    assert all({tuple(p) for p in splits[x]}.isdisjoint({tuple(p) for p in splits[y]})
               for x in splits for y in splits if x != y)
    assert all(any(skill_category(p) == category for p in splits[s]) for s in splits for category in CATEGORY)
    return splits


def make_prompt(pair: tuple[int, int], *, format_id: int = 0) -> str:
    a, b = pair
    if format_id == 0:
        return f"Q: {a}+{b}=?\nA: "
    if format_id == 1:
        return f"What is {a} plus {b}? Answer: "
    raise ValueError("unsupported prompt format")


def make_example(pair: tuple[int, int], *, format_id: int = 0) -> tuple[list[int], list[int], int]:
    prefix = make_prompt(pair, format_id=format_id)
    full = TK.encode(prefix + str(sum(pair)) + "\n")
    tokens, labels = full[:-1], full[1:]
    # A token is scored only when its label predicts the answer or terminating newline.
    labels[:len(TK.encode(prefix)) - 1] = [-100] * (len(TK.encode(prefix)) - 1)
    assert any(label >= 0 for label in labels)
    return tokens, labels, len(full)


def make_batch(pairs: list[tuple[int, int]], cfg: ModelConfig, device: torch.device,
               formats: list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor, int]:
    examples = [make_example(pair, format_id=(formats[i] if formats is not None else 0))
                for i, pair in enumerate(pairs)]
    maximum = max(len(x) for x, _, _ in examples)
    if maximum > cfg.context_size:
        raise ValueError(f"training sample length {maximum} exceeds native context {cfg.context_size}")
    xs, ys = [], []
    for tokens, labels, _ in examples:
        xs.append(tokens + [0] * (maximum - len(tokens)))
        ys.append(labels + [-100] * (maximum - len(labels)))
    return (torch.tensor(xs, dtype=torch.long, device=device),
            torch.tensor(ys, dtype=torch.long, device=device),
            sum(x[2] for x in examples))


@torch.no_grad()
def predict(model: MentraLM, pair: tuple[int, int], *, format_id: int = 0) -> str:
    """Free-running greedy answer, never teacher-forced, with explicit truncation guard."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    tokens = TK.encode(make_prompt(pair, format_id=format_id))
    output = []
    try:
        for _ in range(4):
            x = torch.tensor([tokens[-model.cfg.context_size:]], dtype=torch.long, device=device)
            logits, _ = model(x)
            nxt = int(logits[0, -1].argmax())
            if nxt == 10:
                break
            output.append(nxt)
            tokens.append(nxt)
    finally:
        model.train(was_training)
    return TK.decode(output)


@torch.no_grad()
def evaluate(model: MentraLM, pairs: list[tuple[int, int]], *, format_id: int = 0) -> dict:
    count = {key: 0 for key in CATEGORY}
    correct = {key: 0 for key in CATEGORY}
    for p in pairs:
        category = skill_category(p)
        count[category] += 1
        correct[category] += int(predict(model, p, format_id=format_id) == str(sum(p)))
    return {"correct": sum(correct.values()), "total": sum(count.values()),
            "accuracy": round(sum(correct.values()) / sum(count.values()), 6),
            "by_category": {c: {"correct": correct[c], "total": count[c],
                                 "accuracy": round(correct[c] / count[c], 6)} for c in CATEGORY}}


def run_arm(name: str, cfg: ModelConfig, init_state: dict, splits: dict,
            *, seed: int, steps: int, batch_size: int, eval_every: int,
            device: torch.device, lr: float, output_dir: Path) -> dict:
    rng = random.Random(seed + 814)
    model = MentraLM(cfg).to(device)
    model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    buckets = {c: [p for p in splits["train"] if skill_category(p) == c] for c in CATEGORY}
    selection = {c: 0.5 for c in CATEGORY}
    seen = {c: 0 for c in CATEGORY}
    best_state = copy.deepcopy(model.state_dict())
    best = {"correct": -1, "step": 0}
    log = []
    training_tokens = 0
    start = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        cats = rng.choices(CATEGORY, weights=[selection[c] if name == "adaptive" else 0.5
                                              for c in CATEGORY], k=batch_size)
        pairs = [rng.choice(buckets[c]) for c in cats]
        for c in cats:
            seen[c] += 1
        formats = [rng.randrange(2) for _ in pairs]
        x, target, tokens = make_batch(pairs, cfg, device, formats=formats)
        training_tokens += tokens
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % eval_every == 0 or step == steps:
            diag = evaluate(model, splits["diagnostic"])
            val = evaluate(model, splits["val"])
            if name == "adaptive":
                # Only diagnostic examples (never validation or sealed test) select future lessons.
                errors = {c: max(0.05, 1 - diag["by_category"][c]["accuracy"]) for c in CATEGORY}
                denominator = sum(errors.values())
                selection = {c: errors[c] / denominator for c in CATEGORY}
            if val["correct"] >= best["correct"]:
                best = {"step": step, "correct": val["correct"], "val": val}
                best_state = copy.deepcopy(model.state_dict())
            log.append({"step": step, "batch_loss": round(float(loss.detach()), 6),
                        "diagnostic": diag, "validation": val, "next_sampling_weights": dict(selection)})
            print(f"{name:8s} step={step:4d} loss={float(loss.detach()):.4f} val={val['correct']}/{val['total']} "
                  f"diagnostic={diag['correct']}/{diag['total']}", flush=True)
    elapsed = time.monotonic() - start
    # One and only one test evaluation, after all optimization and checkpoint selection.
    model.load_state_dict(best_state)
    test = evaluate(model, splits["test"])
    ckpt_path = output_dir / (f"mentra-arithmetic-{name}.pt")
    torch.save({"config": asdict(cfg), "model": model.state_dict(), "tokenizer": "utf8-bytes-v1",
                "mode": name, "trained_from_scratch": True, "seed": seed,
                "selected_step": best["step"], "dataset": "verified-addition-unordered-split-v1"}, ckpt_path)
    return {"arm": name, "trained_from_scratch": True, "parameters": model.parameter_count(),
            "steps_executed": steps, "best_step": best["step"], "best_validation": best["val"],
            "final_test_once": test, "training_presentations": steps * batch_size,
            "training_input_bytes_including_targets": training_tokens,
            "diagnostic_evaluations": len(log), "validation_evaluations": len(log),
            "examples_evaluated_for_diagnosis": len(log) * len(splits["diagnostic"]),
            "examples_evaluated_for_validation": len(log) * len(splits["val"]),
            "examples_evaluated_for_final_test": len(splits["test"]),
            "category_presentations": seen, "train_seconds_excluding_final_test": round(elapsed, 3),
            "checkpoint": str(ckpt_path), "log": log}


def run(seed: int, steps: int, batch_size: int, eval_every: int, lr: float, device: str,
        output_dir: Path, d_model: int = 64, threads: int = 2) -> dict:
    if min(steps, batch_size, eval_every, d_model, threads) <= 0 or lr <= 0:
        raise ValueError("training parameters must be positive")
    if d_model % 4:
        raise ValueError("d_model must be divisible by four")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; select a GPU runtime or use cpu")
    torch.set_num_threads(threads)
    output_dir.mkdir(parents=True, exist_ok=True)
    device_obj = torch.device(device)
    cfg = ModelConfig(context_size=64, n_layers=2, n_heads=4, d_model=d_model)
    torch.manual_seed(seed)
    base = MentraLM(cfg)
    init_state = copy.deepcopy(base.state_dict())
    splits = split_pairs(seed + 90000)
    start = time.monotonic()
    outcomes = [run_arm(name, cfg, init_state, splits, seed=seed,
                        steps=steps, batch_size=batch_size, eval_every=eval_every,
                        device=device_obj, lr=lr, output_dir=output_dir)
                for name in ("fixed", "adaptive")]
    split_fingerprints = {s: hashlib.sha256(json.dumps(splits[s], sort_keys=True).encode()).hexdigest()
                          for s in splits}
    report = {"experiment": "native-mentra-scratch-arithmetic-adaptive-vs-fixed-pilot-v1",
              "status": "DEVELOPMENT_ONLY_NOT_GENERAL_REASONING",
              "seed": seed, "model_config": asdict(cfg), "steps": steps, "batch_size": batch_size,
              "lr": lr, "device": device, "split_pair_counts": {k: len(v) for k, v in splits.items()},
              "unordered_pair_sha256": split_fingerprints,
              "data_oracle": "Python integer addition; no external LLM teacher", "pretrained_weights": False,
              "test_policy": "final test evaluated once per selected checkpoint; no access for lesson selection",
              "comparison_budget": "Equal student optimizer updates and example presentations, but token counts, diagnostic inference and total compute explicitly recorded",
              "total_wall_seconds": round(time.monotonic() - start, 3),
              "arms": outcomes, "limitations": [
                  "Single-digit structured arithmetic is a diagnostic, not general-purpose reasoning.",
                  "Both arms share one initialization; independent heldout seeds and task families are still needed.",
                  "Teacher is a verified Python oracle here; optional LLM-generated lessons would require independent verification and licensing.",
                  "A single run does not prove adaptive teaching saves total training data or computation.",
                  "The model has no broad language foundation and may fail both arms."]}
    path = output_dir / "arithmetic_pilot_report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"REPORT={path} TEST fixed={outcomes[0]['final_test_once']['accuracy']:.3f} "
          f"adaptive={outcomes[1]['final_test_once']['accuracy']:.3f}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=20261112)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output-dir", type=Path, default=Path("output/colab_arithmetic_pilot"))
    a = p.parse_args()
    run(a.seed, a.steps, a.batch_size, a.eval_every, a.lr, a.device, a.output_dir, a.d_model, a.threads)


if __name__ == "__main__":
    main()
