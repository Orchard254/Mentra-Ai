"""Train a small Mentra student using next-byte prediction."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from .model import MentraLM, ModelConfig
from .tokenizer import ByteTokenizer


def preset(name: str) -> ModelConfig:
    if name == "micro":
        return ModelConfig(context_size=64, n_layers=2, n_heads=4, d_model=96)
    if name == "30m":
        return ModelConfig(context_size=128, n_layers=9, n_heads=8, d_model=512)
    raise ValueError(f"unknown preset: {name}")


def sample_batch(data: torch.Tensor, batch_size: int, context_size: int, device: str):
    if len(data) <= context_size:
        raise ValueError("training data must contain more bytes than context_size")
    positions = torch.randint(0, len(data) - context_size, (batch_size,))
    x = torch.stack([data[i:i + context_size] for i in positions])
    y = torch.stack([data[i + 1:i + context_size + 1] for i in positions])
    return x.to(device), y.to(device)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    tokenizer = ByteTokenizer()
    corpus = Path(args.data).read_text(encoding="utf-8")
    data = torch.tensor(tokenizer.encode(corpus), dtype=torch.long)
    cfg = preset(args.preset)
    model = MentraLM(cfg).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"model={args.preset}, parameters={model.parameter_count():,}, corpus_bytes={len(data):,}", flush=True)
    for step in range(1, args.steps + 1):
        model.train()
        x, y = sample_batch(data, args.batch_size, cfg.context_size, args.device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(f"step={step} train_loss={loss.item():.4f}", flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(cfg), "model": model.state_dict(), "steps": args.steps, "tokenizer": "utf8-bytes-v1"}, output)
    print(f"saved_checkpoint={output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/foundation.txt")
    parser.add_argument("--preset", choices=["micro", "30m"], default="micro")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--output", default="checkpoints/mentra-v0.1.pt")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if args.steps <= 0 or args.batch_size <= 0 or args.threads <= 0 or args.log_every <= 0:
        parser.error("steps, batch-size, threads and log-every must be positive")
    train(args)


if __name__ == "__main__":
    main()
