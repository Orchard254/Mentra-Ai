"""Decisive capability probe: can the student learn to copy an unseen string?

F2 identity/copying is a legitimate foundation prerequisite. Labels are the
input string itself (deterministic, no teacher model). Trains from fresh weights
and grades on disjoint, unseen strings.

Usage:
    python scripts/copy_capability_test.py [--steps 1200] [--profile foundation]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.inference.language import sample
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
ALPHABET = "abcdefghijkmnpqrstuvwxyz23456789"


def make(strings: list[str], split: str) -> list[dict]:
    rows = []
    for i, s in enumerate(strings):
        text = f"Teacher: Repeat this exactly: {s}\nStudent: {s}"
        rows.append({
            "id": f"COPY-{split}-{i:06d}", "text": text,
            "license": "owner-authorized", "provenance": "deterministic-copy-rule",
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
            "stage": "letters", "split": split,
            "family": f"copy:{split}:v1", "template_family": f"copy:{split}:v1",
            "version": "0.1.0", "storage_location": "generated", "approved": True,
            "consent": "owner-authorized deterministic copy generation 2026-11-17",
        })
    return rows


@torch.no_grad()
def grade(model, tok, rows, max_new_tokens=16):
    was = model.training
    model.eval()
    hits = term = 0
    samples = []
    try:
        for r in rows:
            prompt = "\n".join(r["text"].splitlines()[:-1]) + "\nStudent: "
            expected = r["text"].splitlines()[-1].split(":", 1)[1].strip()
            out = sample(model, tok, prompt, max_new_tokens=max_new_tokens, greedy=True)
            ids = list(out["token_ids"])
            if 2 in ids:
                ids = ids[: ids.index(2)]
            got = tok.decode(ids, errors="replace").strip()
            hit = got == expected
            hits += int(hit)
            term += int(out["terminated"])
            if len(samples) < 8:
                samples.append({"expected": expected, "got": got, "hit": hit})
    finally:
        model.train(was)
    return {"n": len(rows), "hits": hits, "exact_accuracy": round(hits / len(rows), 4),
            "termination_rate": round(term / len(rows), 4), "samples": samples}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--profile", default="foundation", choices=["smoke", "foundation"])
    ap.add_argument("--length", type=int, default=4)
    ap.add_argument("--count", type=int, default=3000)
    ap.add_argument("--output", default="output/copy-capability")
    args = ap.parse_args()

    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)

    rng = random.Random(1701)
    strings = set()
    while len(strings) < args.count + 400:
        strings.add("".join(rng.choice(ALPHABET) for _ in range(args.length)))
    strings = sorted(strings)
    train_rows = make(strings[: args.count], "train")
    hold_rows = make(strings[args.count :], "development")
    overlap = set(strings[: args.count]) & set(strings[args.count :])
    assert not overlap

    tok = ByteBPE.load(TOKENIZER)
    cfg = LanguageConfig.smoke() if args.profile == "smoke" else LanguageConfig.foundation()
    baseline = grade(LanguageModel(cfg), tok, hold_rows)
    records = train_rows + hold_rows
    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8, learning_rate=1e-3,
        eval_every=200, profile=args.profile, stages=("letters",),
        lesson_id="V2/F2/copy-capability",
        training_ids=tuple(r["id"] for r in train_rows),
        development_ids=tuple(r["id"] for r in hold_rows),
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=1800.0,
    )
    report = train(records, tok, out, opts)
    state = load(report["checkpoint"])
    hold = grade(restore_model(state), tokenizer_from_state(state), hold_rows)
    seen = grade(restore_model(state), tokenizer_from_state(state), train_rows[:300])
    result = {
        "task": "copy a single unseen string (F2 identity/copying)",
        "profile": args.profile, "steps": args.steps, "string_length": args.length,
        "train_strings": len(train_rows), "unseen_holdout": len(hold_rows),
        "string_overlap": len(overlap),
        "baseline_untrained_unseen": baseline,
        "trained_seen": seen, "trained_unseen": hold,
        "train_loss": {"first": report["loss_history"][0]["train"]["loss"],
                       "last": report["loss_history"][-1]["train"]["loss"]},
        "checkpoint": report["checkpoint"], "weights_sha256": report["weights_sha256"],
        "claim_boundary": "capability diagnostic; labels are deterministic copies, not a teacher model",
    }
    (out / "copy.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
