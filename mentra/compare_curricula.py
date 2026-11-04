"""Mentra V0.4b: matched-step adaptive-vs-fixed curriculum experiment.

Validation question wordings are absent from training and the final test
wordings are absent from both. Final test data is only examined AFTER all
checkpoint-selection decisions. Both arms start with identical V0.3 weights.
"""

import argparse
import copy
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch

from .evaluate import evaluate_bytes
from .model import MentraLM, ModelConfig
from .qa_data import QAExample, SKILLS, examples
from .teach import greedy_answer, qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch

TRAIN_WORDINGS = {
    "who": ("Who? ", "Who acted? ", "Which person? ", "Name actor: ", "Who was it? "),
    "action": ("Action? ", "What happened? ", "Which action? ", "Name activity: ", "Activity? "),
}
VALIDATION_WORDINGS = {
    "who": ("Identify who: ", "Who did it? "),
    "action": ("What action? ", "State action: "),
}
TEST_WORDINGS = {
    "who": ("Name the person: ", "Identify actor: "),
    "action": ("What did they do? ", "Describe deed: "),
}
ORIGINAL_WORDINGS = {"who": ("Who? ",), "action": ("Action? ",)}


def validate_wording_separation() -> None:
    for skill in SKILLS:
        train, val, test = map(set, (TRAIN_WORDINGS[skill], VALIDATION_WORDINGS[skill], TEST_WORDINGS[skill]))
        assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)


def with_wording(e: QAExample, wording: str) -> QAExample:
    return QAExample(prompt=f"{e.sentence}\n{wording}", answer=e.answer, skill=e.skill, sentence=e.sentence)


def fits(e: QAExample, context_size: int) -> bool:
    return len((e.prompt + e.answer + "\n").encode("utf-8")) - 1 <= context_size


def build_lesson_pool(split: dict[str, list[QAExample]], context_size: int) -> dict[str, list[QAExample]]:
    pools = {}
    for skill in SKILLS:
        pools[skill] = [lesson for e in split[skill] for w in TRAIN_WORDINGS[skill]
                        if fits(lesson := with_wording(e, w), context_size)]
        if not pools[skill]:
            raise ValueError(f"No training examples for {skill}")
    return pools


def measure(model: MentraLM, split: dict[str, list[QAExample]], wordings: dict,
            tokenizer: ByteTokenizer) -> dict[str, dict[str, dict[str, float | int]]]:
    """Exact answer match; denominators disclose context-window exclusions."""
    results = {}
    for skill in SKILLS:
        results[skill] = {}
        for wording in wordings[skill]:
            eligible = [q for e in split[skill] if fits(q := with_wording(e, wording), model.cfg.context_size)]
            if not eligible:
                raise ValueError(f"No eligible examples: {skill}, {wording!r}")
            correct = sum(greedy_answer(model, e.prompt, tokenizer) == e.answer for e in eligible)
            results[skill][wording] = {"correct": correct, "total": len(eligible),
                                       "accuracy": round(correct / len(eligible), 6)}
    return results


def aggregate(results: dict) -> dict[str, float | int]:
    correct = sum(row["correct"] for v in results.values() for row in v.values())
    total = sum(row["total"] for v in results.values() for row in v.values())
    return {"correct": correct, "total": total, "accuracy": round(correct / total, 6)}


def skill_average(results: dict) -> dict[str, float]:
    return {skill: sum(row["accuracy"] for row in wordings.values()) / len(wordings)
            for skill, wordings in results.items()}


def choose_skill(mode: str, skill_scores: dict[str, float], taught_cycles: dict[str, int], cycle: int) -> str:
    if mode == "fixed":
        return SKILLS[(cycle - 1) % len(SKILLS)]
    if mode == "adaptive":
        return min(SKILLS, key=lambda skill: (skill_scores[skill], taught_cycles[skill], SKILLS.index(skill)))
    raise ValueError("unknown curriculum mode")


def load_student(source: str, device: str) -> MentraLM:
    ckpt = torch.load(source, map_location="cpu", weights_only=True)
    if ckpt.get("tokenizer") != "utf8-bytes-v1":
        raise ValueError("Unsupported tokenizer")
    model = MentraLM(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    if model.cfg.context_size < 64:
        raise ValueError("Requires the V0.3 64-byte context window")
    return model.to(device)


def run_strategy(args, mode: str, split: dict, source: str, replay: torch.Tensor,
                 retention: torch.Tensor, baseline_loss: float) -> tuple[dict, MentraLM]:
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = load_student(source, args.device)
    token = ByteTokenizer()
    pools = build_lesson_pool(split["train"], model.cfg.context_size)
    val = measure(model, split["val"], VALIDATION_WORDINGS, token)
    initial_validation = val
    baseline_original = measure(model, split["val"], ORIGINAL_WORDINGS, token)
    original = baseline_original
    best_val = val
    best_score = aggregate(val)["accuracy"]
    best_weights = copy.deepcopy(model.state_dict())
    best_step = 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    taught_cycles = {s: 0 for s in SKILLS}
    log = []
    for cycle in range(1, args.cycles + 1):
        skill = choose_skill(mode, skill_average(val), taught_cycles, cycle)
        taught_cycles[skill] += 1
        for step in range(args.steps_per_cycle):
            slot = step % 10
            if slot == 9:  # 10% language rehearsal
                x, y = sample_batch(replay, args.batch_size, model.cfg.context_size, args.device)
            else:
                # 70% teacher-selected skill, 20% both-skill rehearsal
                chosen = skill if slot < 7 else rng.choice(SKILLS)
                items = pools[chosen]
                selected = [items[i] for i in torch.randint(0, len(items), (args.batch_size,)).tolist()]
                x, y = qa_batch(selected, token, args.device)
            model.train()
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val = measure(model, split["val"], VALIDATION_WORDINGS, token)
        original = measure(model, split["val"], ORIGINAL_WORDINGS, token)
        lang_loss = evaluate_bytes(model, retention, windows=args.retention_windows)["loss"]
        val_score = aggregate(val)["accuracy"]
        original_scores = skill_average(original)
        eligible = (val_score > best_score and
                    min(original_scores.values()) >= args.min_old_accuracy and
                    lang_loss <= baseline_loss + args.max_language_loss_increase)
        if eligible:
            best_weights = copy.deepcopy(model.state_dict())
            best_val, best_score, best_step = val, val_score, cycle * args.steps_per_cycle
        record = {"cycle": cycle, "skill": skill, "validation": aggregate(val),
                  "original_validation": aggregate(original),
                  "original_by_skill": original_scores, "language_loss": lang_loss,
                  "last_training_loss": round(loss.item(), 5), "selected": eligible}
        log.append(record)
        print(f"[{mode}] {record}", flush=True)
    model.load_state_dict(best_weights)
    # Test data is not accessed until all model choices have been completed.
    final_test = measure(model, split["test"], TEST_WORDINGS, token)
    final_original = measure(model, split["test"], ORIGINAL_WORDINGS, token)
    selected_language = evaluate_bytes(model, retention, windows=args.retention_windows)["loss"]
    result = {"mode": mode, "best_step": best_step, "gradient_steps": args.cycles * args.steps_per_cycle,
              "initial_validation": initial_validation, "initial_validation_total": aggregate(initial_validation),
              "selected_validation": best_val, "selected_validation_total": aggregate(best_val),
              "final_unseen_wording": final_test, "final_unseen_total": aggregate(final_test),
              "final_original": final_original, "final_original_total": aggregate(final_original),
              "initial_original_validation": baseline_original,
              "selected_language_validation_loss": selected_language, "log": log}
    return result, model


def run(args):
    if min(args.cycles, args.steps_per_cycle, args.batch_size, args.threads, args.retention_windows) < 1:
        raise ValueError("training and evaluation sizes must be positive")
    if not 0 < args.lr < 0.1 or not 0 <= args.min_old_accuracy <= 1 or args.max_language_loss_increase < 0:
        raise ValueError("invalid hyperparameters")
    validate_wording_separation()
    torch.set_num_threads(args.threads)
    split = examples(args.dataset_seed)
    tokenizer = ByteTokenizer()
    replay = torch.tensor(tokenizer.encode(Path(args.replay).read_text(encoding="utf-8")), dtype=torch.long)
    retention = torch.tensor(tokenizer.encode(Path(args.retention_val).read_text(encoding="utf-8")), dtype=torch.long)
    initial = load_student(args.init_from, args.device)
    baseline_loss = evaluate_bytes(initial, retention, windows=args.retention_windows)["loss"]
    spec = {"seed": args.seed, "dataset_seed": args.dataset_seed, "cycles": args.cycles,
            "steps_per_cycle": args.steps_per_cycle, "batch_size": args.batch_size,
            "learning_rate": args.lr, "teacher": "validation-weakest skill with tie balancing",
            "baseline": "alternate skills each cycle",
            "initial_checkpoint": args.init_from,
            "retention_budget": args.max_language_loss_increase,
            "min_old_accuracy": args.min_old_accuracy}
    results = {}
    for mode in ("fixed", "adaptive"):
        results[mode], model = run_strategy(args, mode, split, args.init_from, replay, retention, baseline_loss)
        destination = Path(args.output_dir) / f"mentra-v0.4b-{mode}.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(model.cfg), "model": model.state_dict(),
                    "source": args.init_from, "tokenizer": "utf8-bytes-v1", "strategy": mode}, destination)
    # Baseline test after both checkpoints are chosen.
    baseline = {"final_unseen_wording": measure(initial, split["test"], TEST_WORDINGS, tokenizer),
                "final_original": measure(initial, split["test"], ORIGINAL_WORDINGS, tokenizer)}
    baseline["final_unseen_total"] = aggregate(baseline["final_unseen_wording"])
    baseline["final_original_total"] = aggregate(baseline["final_original"])
    report = {"experiment": "mentra-v0.4b-adaptive-vs-fixed", "protocol": spec,
              "initial_language_loss": baseline_loss, "untouched_v0.3": baseline,
              "results": results,
              "limitations": ["Shared grammar and vocabulary across splits",
                              "Few source sentences in final test and two skills",
                              "Question wording transfer, not broad semantic reasoning",
                              "One training seed; no statistical significance",
                              "Same gradient steps and batch size, not strict equality of training-token bytes",
                              "The human-authored lesson text is not generated by an external teacher LLM"]}
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("RESULT SUMMARY", {mode: r["final_unseen_total"] for mode, r in results.items()},
          "untouched", baseline["final_unseen_total"], flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-from", default="checkpoints/mentra-v0.3.pt")
    p.add_argument("--replay", default="data/language_v0.2/train.txt")
    p.add_argument("--retention-val", default="data/language_v0.2/val.txt")
    p.add_argument("--output-dir", default="checkpoints")
    p.add_argument("--report", default="reports/compare_v0.4b.json")
    p.add_argument("--cycles", type=int, default=4)
    p.add_argument("--steps-per-cycle", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.0004)
    p.add_argument("--min-old-accuracy", type=float, default=0.75)
    p.add_argument("--max-language-loss-increase", type=float, default=0.15)
    p.add_argument("--dataset-seed", type=int, default=1327)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--retention-windows", type=int, default=16)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
