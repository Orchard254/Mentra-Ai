"""V0.2 controlled language experiment with held-out validation and checkpointing."""

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .evaluate import evaluate_bytes
from .language_data import write_splits
from .model import MentraLM, ModelConfig
from .tokenizer import ByteTokenizer
from .train import preset, sample_batch


def run(args: argparse.Namespace) -> dict:
    if min(args.steps, args.batch_size, args.eval_every, args.windows, args.threads) < 1:
        raise ValueError("steps, batch-size, eval-every, windows and threads must be positive")
    if args.lr <= 0:
        raise ValueError("learning rate must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    # Dataset seed is deliberately independent from the model/training seed.
    data_dir = Path(args.data_dir)
    manifest = write_splits(data_dir, seed=args.dataset_seed)
    tokenizer = ByteTokenizer()
    splits = {name: torch.tensor(tokenizer.encode((data_dir / f"{name}.txt").read_text(encoding="utf-8")), dtype=torch.long)
              for name in ("train", "val")}
    cfg = preset(args.preset)
    model = MentraLM(cfg).to(args.device)
    origin = None
    if args.init_from:
        checkpoint = torch.load(args.init_from, map_location=args.device, weights_only=True)
        if checkpoint.get("config") != asdict(cfg) or checkpoint.get("tokenizer") != "utf8-bytes-v1":
            raise ValueError("source checkpoint config or tokenizer does not match this experiment")
        model.load_state_dict(checkpoint["model"])
        origin = args.init_from
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    initial = evaluate_bytes(model, splits["val"], windows=args.windows)
    print(f"params={model.parameter_count():,} train_sentences={manifest['splits']['train']['sentences']} "
          f"initial_val_loss={initial['loss']}", flush=True)
    best = initial
    best_step = 0
    best_weights = copy.deepcopy(model.state_dict())
    log = [{"step": 0, "val": initial}]
    for step in range(1, args.steps + 1):
        model.train()
        x, y = sample_batch(splits["train"], args.batch_size, cfg.context_size, args.device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            validation = evaluate_bytes(model, splits["val"], windows=args.windows)
            log.append({"step": step, "train_batch_loss": round(loss.item(), 5), "val": validation})
            print(f"step={step} train_loss={loss.item():.4f} val_loss={validation['loss']:.4f} "
                  f"val_acc={validation['next_byte_accuracy']:.3f}", flush=True)
            if validation["loss"] < best["loss"]:
                best, best_step = validation, step
                best_weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    test_text = (data_dir / "test.txt").read_text(encoding="utf-8")
    test_data = torch.tensor(tokenizer.encode(test_text), dtype=torch.long)
    test = evaluate_bytes(model, test_data, windows=args.windows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(cfg), "model": model.state_dict(), "steps": best_step,
                "tokenizer": "utf8-bytes-v1", "dataset": manifest["dataset"],
                "manifest": manifest, "init_from": origin}, output)
    torch.manual_seed(args.seed + 1)
    tokens = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=args.device)
    sample = tokenizer.decode(model.generate(tokens, max_new_tokens=args.generate_tokens, temperature=args.temperature)[0].tolist())
    report = {"experiment": "mentra-v0.2-controlled-language", "model": asdict(cfg),
              "parameters": model.parameter_count(), "training_seed": args.seed,
              "initial_checkpoint": origin, "dataset": manifest,
              "initial_validation": initial, "best_validation": best, "best_step": best_step,
              "final_test": test, "log": log, "sample": sample,
              "caveat": "Controlled template grammar; held-out sentence combinations reuse vocabulary and structure. Not evidence of general language understanding."}
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"best_step={best_step} test_loss={test['loss']:.4f} test_acc={test['next_byte_accuracy']:.3f}\nsample={sample!r}\ncheckpoint={output}\nreport={report_path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["micro", "30m"], default="micro")
    parser.add_argument("--data-dir", default="data/language_v0.2")
    parser.add_argument("--dataset-seed", type=int, default=2026)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--windows", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--output", default="checkpoints/mentra-v0.2.pt")
    parser.add_argument("--report", default="reports/language_v0.2.json")
    parser.add_argument("--prompt", default="The farmer")
    parser.add_argument("--generate-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.6)
    args = parser.parse_args()
    if args.generate_tokens < 0 or args.temperature <= 0 or not args.prompt:
        parser.error("generate-tokens must be nonnegative, temperature positive, and prompt nonempty")
    run(args)


if __name__ == "__main__":
    main()
