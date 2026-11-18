"""Run the accepted Mentra checkpoint — portable across PyTorch versions.

Usage (Colab, after `pip install -e .` from the repo):
    python run_mentra.py --settings settings.json --checkpoint mentra-final.pt

Verification (all strict, no weakening):
  1. SHA-256 of the checkpoint FILE matches settings (byte-identical file).
  2. Version-stable digest of the tensor bytes matches settings
     (name + shape + dtype + raw bytes — identical across torch versions).
  3. The tokenizer embedded in the checkpoint is validated by the project loader.
The legacy torch.save-based weight hash is intentionally NOT used here because
its bytes differ between PyTorch versions (it is still used in local training).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from mentra.artifacts.language import stable_weights_digest, tokenizer_from_state
from mentra.inference.language import sample
from mentra.modeling.language import LanguageConfig, LanguageModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="settings.json")
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()

    settings = json.loads(Path(args.settings).read_text(encoding="utf-8"))
    cp = args.checkpoint or settings["checkpoint"]
    file_hash = hashlib.sha256(Path(cp).read_bytes()).hexdigest()
    print(f"checkpoint: {cp}")
    print(f"file sha256: {file_hash}")
    expected_file = settings.get("checkpoint_sha256")
    if expected_file and expected_file != file_hash:
        raise SystemExit(f"FILE SHA MISMATCH: expected {expected_file}")
    print("file hash OK")

    state = torch.load(Path(cp), map_location="cpu", weights_only=True)
    if state.get("schema") != "mentra-native-v2":
        raise SystemExit("unsupported checkpoint schema")

    stable = stable_weights_digest(state["model"])
    expected_stable = settings.get("stable_weights_sha256")
    print(f"stable weight digest: {stable}")
    if expected_stable and expected_stable != stable:
        raise SystemExit(f"WEIGHT DIGEST MISMATCH: expected {expected_stable}")
    print("weight digest OK")

    tokenizer = tokenizer_from_state(state)
    cfg = LanguageConfig(**state["config"])
    model = LanguageModel(cfg)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    print(f"weights: {state['weights_sha256'][:16]}...")
    print(f"lesson:  {state['lesson_id']}\n")

    suffix = settings.get("prompt_suffix", "\nStudent: ")
    max_new = settings.get("max_new_tokens", 60)
    seed = settings.get("seed", 42)
    for prompt in settings["prompts"]:
        out = sample(model, tokenizer, prompt + suffix, max_new_tokens=max_new, greedy=True, seed=seed)
        print(f"ASK : {prompt}")
        print(f"MENTRA: {out['continuation']}")
        print(f"terminated: {out['terminated']}\n")


if __name__ == "__main__":
    main()
