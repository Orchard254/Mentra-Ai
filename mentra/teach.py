"""V0.3: diagnose a simple skill, teach it, and verify weight updates.

Train and validation are used by the teacher/controller, while test sentences
are only evaluated once, after selecting the checkpoint. No teacher LLM is
connected in this first reproducible end-to-end experiment.
"""

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .evaluate import evaluate_bytes
from .model import MentraLM, ModelConfig
from .qa_data import QAExample, SKILLS, examples
from .teacher import ChatCompletionsTeacher, LocalDiagnosticTeacher
from .tokenizer import ByteTokenizer
from .train import sample_batch


def qa_batch(items: list[QAExample], tokenizer: ByteTokenizer, device: str):
    """Supervise answer bytes only; prompts are provided, not imitated."""
    if not items:
        raise ValueError("empty teaching batch")
    entries = []
    for e in items:
        prompt = tokenizer.encode(e.prompt)
        full = tokenizer.encode(e.prompt + e.answer + "\n")
        if len(full) < 2:
            raise ValueError("empty sequence")
        if len(full) > 65:
            raise ValueError("example exceeds 64-token context")
        x = full[:-1]
        y = [-100] * (len(prompt) - 1) + full[len(prompt):]
        assert len(x) == len(y)
        entries.append((x, y))
    max_len = max(len(x) for x, _ in entries)
    xx = torch.zeros((len(entries), max_len), dtype=torch.long)
    yy = torch.full((len(entries), max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(entries):
        xx[i, :len(x)] = torch.tensor(x)
        yy[i, :len(y)] = torch.tensor(y)
    return xx.to(device), yy.to(device)


@torch.no_grad()
def greedy_answer(model: MentraLM, prompt: str, tokenizer: ByteTokenizer, limit: int = 28) -> str:
    """Produce only the first answer line using deterministic decoding."""
    was_training = model.training
    model.eval()
    tokens = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=next(model.parameters()).device)
    produced = []
    try:
        for _ in range(limit):
            logits, _ = model(tokens[:, -model.cfg.context_size:])
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
            number = int(nxt[0, 0])
            if number == 10:  # newline
                break
            produced.append(number)
            tokens = torch.cat((tokens, nxt), dim=1)
    finally:
        model.train(was_training)
    return tokenizer.decode(produced).strip()


def per_skill_accuracy(model, split: dict[str, list[QAExample]], tokenizer: ByteTokenizer):
    return {skill: sum(greedy_answer(model, e.prompt, tokenizer) == e.answer for e in split[skill]) / len(split[skill])
            for skill in SKILLS}


def run(args):
    if min(args.cycles, args.steps_per_cycle, args.batch_size, args.threads) < 1:
        raise ValueError("cycles, steps per cycle, batch size and threads must be positive")
    if not 0 < args.lr <= 0.1:
        raise ValueError("learning rate must be in (0, .1]")
    if not 0 < args.mastery_threshold <= 1 or not 0 <= args.max_qa_regression <= 1:
        raise ValueError("invalid mastery or regression thresholds")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    tokenizer = ByteTokenizer()
    split = examples(args.dataset_seed)
    ckpt = torch.load(args.init_from, map_location="cpu", weights_only=True)
    if ckpt.get("tokenizer") != "utf8-bytes-v1":
        raise ValueError("unsupported tokenizer checkpoint")
    model = MentraLM(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(args.device)
    if model.cfg.context_size < 64:
        raise ValueError("student context window must be at least 64 bytes")
    if args.teacher == "local":
        teacher = LocalDiagnosticTeacher()
    elif args.teacher == "chat-completions":
        teacher = ChatCompletionsTeacher(args.teacher_model, args.teacher_endpoint)
    else:
        raise ValueError(f"unsupported teacher type: {args.teacher}")
    raw_replay = Path(args.replay).read_text(encoding="utf-8")
    replay = torch.tensor(tokenizer.encode(raw_replay), dtype=torch.long)
    retention_text = Path(args.retention_val).read_text(encoding="utf-8")
    retention_data = torch.tensor(tokenizer.encode(retention_text), dtype=torch.long)
    initial_validation = per_skill_accuracy(model, split["val"], tokenizer)
    initial_retention = evaluate_bytes(model, retention_data, windows=32)
    print(f"initial validation={initial_validation} retention_loss={initial_retention['loss']:.4f}", flush=True)
    best_weights = copy.deepcopy(model.state_dict())
    best_scores = initial_validation
    best_utility = sum(initial_validation.values()) / len(SKILLS)
    best_cycle = 0
    logs = []
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for cycle in range(1, args.cycles + 1):
        before = per_skill_accuracy(model, split["val"], tokenizer)
        lesson = teacher.plan(before)
        pool = split["train"][lesson.skill]
        prior_skills = [s for s in SKILLS if s != lesson.skill and best_scores[s] >= 0.75]
        for step in range(args.steps_per_cycle):
            model.train()
            slot = step % 10
            if slot == 9:  # 10% foundational text rehearsal
                x, y = sample_batch(replay, args.batch_size, model.cfg.context_size, args.device)
            else:
                # 40% QA replay of previously mastered skills prevents the
                # second subject from simply overwriting the first.
                chosen_skill = (prior_skills[step % len(prior_skills)]
                                if prior_skills and slot in (2, 4, 6, 8) else lesson.skill)
                pool_for_step = split["train"][chosen_skill]
                indices = torch.randint(0, len(pool_for_step), (args.batch_size,)).tolist()
                x, y = qa_batch([pool_for_step[i] for i in indices], tokenizer, args.device)
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        after = per_skill_accuracy(model, split["val"], tokenizer)
        retention = evaluate_bytes(model, retention_data, windows=32)
        utility = sum(after.values()) / len(SKILLS)
        # Validate skill retention and held-out language loss before promotion.
        allowed_regression = args.max_retention_loss_increase
        acceptable = retention["loss"] <= initial_retention["loss"] + allowed_regression
        previous_skills_retained = all(
            after[skill] >= best_scores[skill] - args.max_qa_regression
            for skill in SKILLS if best_scores[skill] >= 0.75
        )
        selected = acceptable and previous_skills_retained and utility > best_utility
        if selected:
            best_weights = copy.deepcopy(model.state_dict())
            best_scores = after
            best_utility = utility
            best_cycle = cycle
        record = {"cycle": cycle, "plan": asdict(lesson), "before": before, "after": after,
                  "retention_loss": retention["loss"], "retained_prior_skills": previous_skills_retained,
                  "within_language_retention_budget": acceptable, "selected": selected,
                  "train_last_batch_loss": round(loss.item(), 6)}
        logs.append(record)
        print(json.dumps(record), flush=True)
        if not selected:
            # No regressions are silently promoted. Rewind failed lessons.
            model.load_state_dict(best_weights)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        if best_scores and min(best_scores.values()) >= args.mastery_threshold:
            print("Validation mastery threshold achieved; stopping training.", flush=True)
            break
    model.load_state_dict(best_weights)
    # The test answers were not accessed by the teacher or checkpoint selector.
    final_test = per_skill_accuracy(model, split["test"], tokenizer)
    final_retention = evaluate_bytes(model, retention_data, windows=32)
    examples_after = [{"skill": skill, "prompt": e.prompt, "expected": e.answer,
                       "generated": greedy_answer(model, e.prompt, tokenizer)}
                      for skill in SKILLS for e in split["test"][skill][:2]]
    report = {"experiment": "mentra-v0.3-bounded-teacher-qa", "teacher": args.teacher,
              "initial_validation": initial_validation, "best_validation": best_scores,
              "best_cycle": best_cycle, "final_test": final_test,
              "initial_retention_loss": initial_retention["loss"],
              "final_retention_loss": final_retention["loss"], "log": logs,
              "mastery_threshold": args.mastery_threshold,
              "samples_from_test_after_selection": examples_after,
              "training": {"cycles_limit": args.cycles, "steps_per_cycle": args.steps_per_cycle,
                            "batch_size": args.batch_size, "lr": args.lr,
                            "max_qa_regression": args.max_qa_regression,
                            "max_retention_loss_increase": args.max_retention_loss_increase},
              "dataset_seed": args.dataset_seed, "training_seed": args.seed,
              "checkpoint": args.output,
              "caveats": ["Local teacher is a deterministic controller; external LLM is optional, not validated here.",
                          "Held-out sentence pairs reuse existing vocabulary and templates.",
                          "Retention is measured on held-out V0.2 validation sentences, distinct from training rehearsal.",
                          "Small test size: 12 sentences per skill, no confidence interval."]}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.cfg), "model": model.state_dict(),
                "tokenizer": "utf8-bytes-v1", "source": args.init_from,
                "teacher": args.teacher, "best_cycle": best_cycle}, out)
    target = Path(args.report)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"best_cycle={best_cycle} test={final_test} report={target} checkpoint={out}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-from", default="checkpoints/mentra-v0.2.pt")
    parser.add_argument("--teacher", choices=["local", "chat-completions"], default="local")
    parser.add_argument("--teacher-model", default="")
    parser.add_argument("--teacher-endpoint", default="https://api.openai.com/v1/chat/completions")
    parser.add_argument("--replay", default="data/language_v0.2/train.txt")
    parser.add_argument("--retention-val", default="data/language_v0.2/val.txt")
    parser.add_argument("--output", default="checkpoints/mentra-v0.3.pt")
    parser.add_argument("--report", default="reports/qa_v0.3.json")
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--steps-per-cycle", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--max-retention-loss-increase", type=float, default=0.2)
    parser.add_argument("--max-qa-regression", type=float, default=0.1)
    parser.add_argument("--mastery-threshold", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-seed", type=int, default=1327)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
