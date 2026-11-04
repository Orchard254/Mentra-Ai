"""V0.5 controlled copy primitive with independent held-out strings.

Training is on an explicitly disjoint, deterministic pool of strings. This is
not evidence of broad entity extraction: the deliberately small alphabet and
short prompts make this a first mechanistic curriculum experiment.
"""

import argparse
import copy
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .evaluate import evaluate_bytes
from .model import MentraLM, ModelConfig
from .qa_data import SKILLS, examples
from .teach import greedy_answer, per_skill_accuracy, qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch

ALPHABET = "abcdefghi"
LENGTHS = (2, 3, 4)


@dataclass(frozen=True)
class CopyExample:
    text: str
    prompt: str
    answer: str


def make_splits(seed: int = 202605, train_size: int = 1500,
                validation_size: int = 90, test_size: int = 90) -> dict[str, list[CopyExample]]:
    """Sample unique held-out sequences; lengths and character set are shared."""
    if min(train_size, validation_size, test_size) <= 0:
        raise ValueError("all split sizes must be positive")
    # 9^2 + 9^3 + 9^4 = 7,371 strings available.
    population = [a + b for a in ALPHABET for b in ALPHABET]
    population += [a + b + c for a in ALPHABET for b in ALPHABET for c in ALPHABET]
    population += [a + b + c + d for a in ALPHABET for b in ALPHABET
                   for c in ALPHABET for d in ALPHABET]
    if train_size + validation_size + test_size > len(population):
        raise ValueError("requested split larger than the unique sequence population")
    random.Random(seed).shuffle(population)
    result = {}
    pos = 0
    for name, size in (("train", train_size), ("val", validation_size), ("test", test_size)):
        selected = population[pos:pos + size]
        pos += size
        result[name] = [CopyExample(text=s, prompt=f"Copy: {s}\nAnswer: ", answer=s) for s in selected]
    ids = [{x.text for x in rows} for rows in result.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    return result


def copy_batch(items: list[CopyExample], device: str):
    """Reuse the tested V0.3 answer-only supervision implementation."""
    return qa_batch(items, ByteTokenizer(), device)


def score_copy(model: MentraLM, items: list[CopyExample],
               tokenizer: ByteTokenizer) -> dict:
    successes = 0
    correct_chars = 0
    expected_chars = 0
    details = []
    for item in items:
        output = greedy_answer(model, item.prompt, tokenizer, limit=10)
        successes += int(output == item.answer)
        correct_chars += sum(a == b for a, b in zip(output, item.answer))
        expected_chars += len(item.answer)
        if len(details) < 4:
            details.append({"input": item.text, "prediction": output})
    return {"exact": successes, "total": len(items),
            "accuracy": round(successes / len(items), 5),
            "aligned_char_accuracy": round(correct_chars / expected_chars, 5),
            "samples": details}


def run(args) -> dict:
    if min(args.steps, args.batch_size, args.eval_every, args.threads) < 1:
        raise ValueError("steps, batch_size, eval_every, threads must be positive")
    if not 0 < args.lr < 0.1 or args.max_language_loss_increase < 0:
        raise ValueError("invalid learning parameters")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    tokenizer = ByteTokenizer()
    pools = make_splits(args.dataset_seed)
    checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=True)
    if checkpoint.get("tokenizer") != "utf8-bytes-v1":
        raise ValueError("unsupported checkpoint tokenizer")
    model = MentraLM(ModelConfig(**checkpoint["config"])).to(args.device)
    model.load_state_dict(checkpoint["model"])
    if model.cfg.context_size < 64:
        raise ValueError("V0.5 requires >=64-byte context")
    replay_text = Path(args.replay).read_text(encoding="utf-8")
    replay = torch.tensor(tokenizer.encode(replay_text), dtype=torch.long)
    retention_text = Path(args.retention_val).read_text(encoding="utf-8")
    retention = torch.tensor(tokenizer.encode(retention_text), dtype=torch.long)
    previous = examples(args.qa_seed)
    initial_copy = score_copy(model, pools["val"], tokenizer)
    initial_qa = per_skill_accuracy(model, previous["val"], tokenizer)
    initial_language = evaluate_bytes(model, retention, windows=24)["loss"]
    initial_utility = initial_copy["accuracy"]
    best = copy.deepcopy(model.state_dict())
    best_step, best_val, best_qa, best_language = 0, initial_copy, initial_qa, initial_language
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    logs = []
    for step in range(1, args.steps + 1):
        model.train()
        slot = step % 10
        if slot == 0:
            x, y = sample_batch(replay, args.batch_size, model.cfg.context_size, args.device)
        elif slot in (3, 7):
            skill = SKILLS[(step // 10) % 2]
            qa_pool = previous["train"][skill]
            ix = torch.randint(0, len(qa_pool), (args.batch_size,)).tolist()
            x, y = qa_batch([qa_pool[i] for i in ix], tokenizer, args.device)
        else:
            ix = torch.randint(0, len(pools["train"]), (args.batch_size,)).tolist()
            x, y = copy_batch([pools["train"][i] for i in ix], args.device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            validation = score_copy(model, pools["val"], tokenizer)
            qa_scores = per_skill_accuracy(model, previous["val"], tokenizer)
            language = evaluate_bytes(model, retention, windows=24)["loss"]
            retained_qa = all(qa_scores[s] >= initial_qa[s] - args.qa_regression for s in SKILLS)
            retained_language = language <= initial_language + args.max_language_loss_increase
            selected = validation["accuracy"] > initial_utility and retained_qa and retained_language
            logs.append({"step": step, "validation": validation,
                         "qa_validation": qa_scores, "language_loss": language,
                         "retained_qa": retained_qa, "retained_language": retained_language,
                         "selected": selected, "train_batch_loss": round(loss.item(), 5)})
            print(f"step={step} copy={validation['exact']}/{validation['total']} "
                  f"qa={qa_scores} language={language:.4f} selected={selected}", flush=True)
            if selected:
                best = copy.deepcopy(model.state_dict())
                best_step, best_val, best_qa, best_language = step, validation, qa_scores, language
                initial_utility = validation["accuracy"]
    model.load_state_dict(best)
    # True held-out copy test only after the selection is locked.
    final_copy = score_copy(model, pools["test"], tokenizer)
    final_qa = per_skill_accuracy(model, previous["test"], tokenizer)
    report = {
        "experiment": "mentra-v0.5-copy-primitive", "training_seed": args.seed,
        "dataset_seed": args.dataset_seed, "source": args.init_from,
        "alphabet": ALPHABET, "lengths": LENGTHS,
        "split_sha256": {k: hashlib.sha256("\n".join(e.text for e in v).encode()).hexdigest()
                         for k, v in pools.items()},
        "split_sizes": {k: len(v) for k, v in pools.items()},
        "initial_copy_validation": initial_copy, "best_copy_validation": best_val,
        "best_step": best_step, "final_copy_test": final_copy,
        "initial_qa_validation": initial_qa, "best_qa_validation": best_qa,
        "final_qa_test": final_qa, "initial_language_val_loss": initial_language,
        "best_language_val_loss": best_language,
        "train_mix": {"copy": 0.7, "old_qa": 0.2, "language": 0.1},
        "training_steps": args.steps, "batch_size": args.batch_size,
        "learning_rate": args.lr, "logs": logs,
        "interpretation": "Short byte-string copying in a 9-character alphabet; not arbitrary language understanding or entity extraction.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.cfg), "model": model.state_dict(),
                "tokenizer": "utf8-bytes-v1", "source": args.init_from,
                "best_step": best_step}, output)
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"best={best_step}, test={final_copy['exact']}/{final_copy['total']}, "
          f"qa_test={final_qa}, checkpoint={output}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-from", default="checkpoints/mentra-v0.3.pt")
    parser.add_argument("--replay", default="data/language_v0.2/train.txt")
    parser.add_argument("--retention-val", default="data/language_v0.2/val.txt")
    parser.add_argument("--output", default="checkpoints/mentra-v0.5-copy.pt")
    parser.add_argument("--report", default="reports/copy_v0.5.json")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--dataset-seed", type=int, default=202605)
    parser.add_argument("--qa-seed", type=int, default=1327)
    parser.add_argument("--qa-regression", type=float, default=0.1)
    parser.add_argument("--max-language-loss-increase", type=float, default=0.15)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
