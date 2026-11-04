"""Generate text with a trained Mentra checkpoint."""

import argparse

import torch

from .model import MentraLM, ModelConfig
from .tokenizer import ByteTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/mentra-v0.1.pt")
    parser.add_argument("--prompt", default="The farmer")
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    if args.tokens < 0 or args.temperature <= 0 or not args.prompt:
        parser.error("tokens must be nonnegative, temperature positive, and prompt nonempty")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["tokenizer"] != "utf8-bytes-v1":
        raise ValueError("unsupported tokenizer in checkpoint")
    model = MentraLM(ModelConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    tokenizer = ByteTokenizer()
    tokens = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long)
    result = model.generate(tokens, max_new_tokens=args.tokens, temperature=args.temperature)
    print(tokenizer.decode(result[0].tolist()))


if __name__ == "__main__":
    main()
