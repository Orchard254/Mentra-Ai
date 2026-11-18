"""Run the accepted Mentra checkpoint. Single file for the Colab handoff.

Usage (in Colab, after `pip install -e .` from the repo):
    python run_mentra.py --settings settings.json --checkpoint mentra-final.pt

Loads the checkpoint's own embedded tokenizer, then answers each configured
prompt by appending the training-format suffix (`\nStudent: `) and decoding
the model's greedy continuation until end-of-turn.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.inference.language import sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="settings.json")
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()

    settings = json.loads(Path(args.settings).read_text(encoding="utf-8"))
    cp = args.checkpoint or settings["checkpoint"]
    expected = settings.get("checkpoint_sha256")
    actual = hashlib.sha256(Path(cp).read_bytes()).hexdigest()
    print(f"checkpoint: {cp}")
    print(f"sha256:     {actual}")
    if expected and expected != actual:
        raise SystemExit(f"SHA MISMATCH: expected {expected}")

    state = load(cp)
    model = restore_model(state)
    tokenizer = tokenizer_from_state(state)
    print(f"weights:    {state['weights_sha256'][:16]}...")
    print(f"lesson:     {state['lesson_id']}\n")

    suffix = settings.get("prompt_suffix", "\nStudent: ")
    max_new = settings.get("max_new_tokens", 60)
    seed = settings.get("seed", 42)
    for prompt in settings["prompts"]:
        full = prompt + suffix
        out = sample(model, tokenizer, full, max_new_tokens=max_new, greedy=True, seed=seed)
        print(f"ASK : {prompt}")
        print(f"MENTRA: {out['continuation']}")
        print(f"terminated: {out['terminated']}\n")


if __name__ == "__main__":
    main()
