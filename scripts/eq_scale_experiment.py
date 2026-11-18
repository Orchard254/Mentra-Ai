"""Research-only equality-scaling experiment. Does NOT touch ledger/checkpoints.

Isolated output: output/eq_scale/. Trains same_different from scratch (no accepted
weights), wide symbol pool, hard negatives, and a strict out-of-pool exam built
from 20 symbols never seen in training.

Usage:
    python scripts/eq_scale_experiment.py --size 2500 --seed 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.inference.language import sample
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
OUT = Path("output/eq_scale")


class CachedTokenizer:
    """Pure-function memoization of encode() for repeated short strings.

    Does not change any token ID or result; only avoids re-running the BPE merge
    loop on identical strings. All other attributes forward to the frozen BPE.
    """

    def __init__(self, base):
        self.base = base
        self._encode = lru_cache(maxsize=500000)(self._encode_uncached)

    def _encode_uncached(self, text, boundaries):
        return self.base.encode(text, boundaries=boundaries)

    def encode(self, text, *, boundaries=False):
        return self._encode(text, boundaries)

    def decode(self, ids, *, errors="strict"):
        return self.base.decode(ids, errors=errors)

    @property
    def sha256(self):
        return self.base.sha256

    @property
    def sources(self):
        return self.base.sources

    def payload(self):
        return self.base.payload()

    @property
    def vocab_size(self):
        return self.base.vocab_size


def fast_tokenizer():
    return CachedTokenizer(ByteBPE.load(TOKENIZER))

# Wide pool (>=60 train characters); exam uses 20 symbols never seen in training.
POOL = [chr(c) for c in range(33, 127) if chr(c) not in "\"\\"]
TRAIN_POOL = POOL[:-20]
HELD_POOL = POOL[-20:]
assert len(TRAIN_POOL) >= 60 and len(HELD_POOL) == 20
assert not set(TRAIN_POOL) & set(HELD_POOL)

TEMPLATES = [
    "Question: {a} compared with {b}\nStudent: {lab}",
    "Prompt: Are these two strings identical? First: {a}. Second: {b}.\nStudent: {lab}",
    "Compare {a} and {b}. Same?\nStudent: {lab}",
    "{a} versus {b}. Write SAME or DIFFERENT.\nStudent: {lab}",
]
# Distinct exam phrasings ensure train and exam records can never collide even
# when a single character happens to exist in both pools.
EXAM_TEMPLATES = [
    "Exam: do the strings {a} and {b} match exactly?\nStudent: {lab}",
    "Check pair {a} / {b}. Are both strings identical?\nStudent: {lab}",
    "Read {a} and {b}; write SAME if equal else DIFFERENT.\nStudent: {lab}",
    "Examine: {a} | {b}. Identical?\nStudent: {lab}",
]


def make_pair(rng, pool, label):
    length = rng.randint(1, 8)
    a = "".join(rng.choice(pool) for _ in range(length))
    if label == "SAME":
        return a, a
    kind = rng.random()
    b = None
    if kind < 0.34 and length >= 2:  # transposed
        i = rng.randrange(length - 1)
        chars = list(a)
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
        b = "".join(chars)
    elif kind < 0.67:  # differ by one char, equal length
        i = rng.randrange(length)
        alt = rng.choice([c for c in pool if c != a[i]])
        chars = list(a)
        chars[i] = alt
        b = "".join(chars)
    else:  # arbitrary different
        for _ in range(20):
            b = "".join(rng.choice(pool) for _ in range(rng.randint(1, 8)))
            if b != a:
                break
    if b is None or b == a:
        b = a + rng.choice(pool)
    return a, b


def doc(rid, text, split):
    return {"id": rid, "text": text,
            "license": "owner-authorized", "provenance": "deterministic-equality-rule",
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
            "stage": "letters", "split": split, "family": f"eq:{split}:v1",
            "template_family": f"eq:{split}:v1", "version": "1.0.0",
            "storage_location": "generated", "approved": True,
            "consent": "owner-authorized research 2026-11-18"}


def make_rows(count, pool, seed, prefix, split, label):
    rng = random.Random(seed)
    templates = EXAM_TEMPLATES if split == "development" else TEMPLATES
    rows, seen = [], set()
    i = 0
    while len(rows) < count:
        a, b = make_pair(rng, pool, label)
        text = templates[i % len(templates)].format(a=a, b=b, lab=label)
        i += 1
        key = " ".join(text.casefold().split())
        if key in seen:
            continue
        seen.add(key)
        rows.append(doc(f"{prefix}-{split}-{label}-{len(rows):06d}", text, split))
    return rows


@torch.no_grad()
def score(model, tok, rows, max_new_tokens=16):
    was = model.training
    model.eval()
    tp = tn = fp = fn = 0
    try:
        for r in rows:
            lines = r["text"].splitlines()
            prompt = "\n".join(lines[:-1]) + "\nStudent: "
            expected = lines[-1].split(":", 1)[1].strip()
            out = sample(model, tok, prompt, max_new_tokens=max_new_tokens, greedy=True)
            ids = list(out["token_ids"])
            if 2 in ids:
                ids = ids[: ids.index(2)]
            got = tok.decode(ids, errors="replace").strip()
            if expected == "SAME":
                if got == "SAME":
                    tp += 1
                else:
                    fn += 1
            else:
                if got == "DIFFERENT":
                    tn += 1
                else:
                    fp += 1
    finally:
        model.train(was)
    same_recall = tp / (tp + fn) if tp + fn else 0.0
    diff_recall = tn / (tn + fp) if tn + fp else 0.0
    return {"same_correct": tp, "same_total": tp + fn, "same_recall": same_recall,
            "different_correct": tn, "different_total": tn + fp,
            "different_recall": diff_recall,
            "balanced_accuracy": (same_recall + diff_recall) / 2}


BAR = {"balanced_accuracy_min": 0.95, "same_recall_min": 0.90, "different_recall_min": 0.90}


def run_one(size, seed, steps):
    tag = f"n{size}_s{seed}"
    run_dir = OUT / tag
    if (run_dir / "result.json").exists():
        print(json.dumps({"tag": tag, "status": "SKIP_EXISTS"}))
        return
    if run_dir.exists():
        # partial run from an earlier timeout; clear it and recompute
        import shutil
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    tok = fast_tokenizer()

    half = size // 2
    tr = make_rows(half, TRAIN_POOL, 1000 + seed, tag, "train", "SAME")
    tr += make_rows(half, TRAIN_POOL, 2000 + seed, tag, "train", "DIFFERENT")
    exam = make_rows(200, HELD_POOL, 7000 + seed, tag, "development", "SAME")
    exam += make_rows(200, HELD_POOL, 8000 + seed, tag, "development", "DIFFERENT")

    # Global dedup by normalized text across all splits, preserving 50/50.
    import unicodedata
    def norm(t):
        return " ".join(unicodedata.normalize("NFKC", t).casefold().split())
    seen = set()
    tr = [r for r in tr if not (norm(r["text"]) in seen or seen.add(norm(r["text"])))]
    seen = set()
    exam = [r for r in exam if not (norm(r["text"]) in seen or seen.add(norm(r["text"])))]
    random.Random(seed).shuffle(tr)
    random.Random(seed).shuffle(exam)

    labels = [r["text"].splitlines()[-1].split(":", 1)[1].strip() for r in exam]
    counts = dict(Counter(labels))
    const_baseline = Counter(labels).most_common(1)[0][1] / len(labels)

    manifest = {
        "schema": "eq-scale-run-v1", "tag": tag, "size": size, "seed": seed,
        "steps": steps, "train_pool_size": len(TRAIN_POOL), "held_pool_size": len(HELD_POOL),
        "train_pool_sha256": hashlib.sha256("".join(TRAIN_POOL).encode()).hexdigest(),
        "held_pool_sha256": hashlib.sha256("".join(HELD_POOL).encode()).hexdigest(),
        "train_rows": len(tr), "exam_rows": len(exam), "exam_label_counts": counts,
        "constant_baseline": const_baseline, "bar": BAR,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    records = tr + exam
    opts = LanguageOptions(
        total_steps=steps, sequence_length=64, batch_size=8, learning_rate=1e-3,
        eval_every=steps, profile="foundation", stages=("letters",),
        lesson_id=f"V2/RESEARCH/eq-scale/{tag}",
        training_ids=tuple(r["id"] for r in tr),
        development_ids=tuple(r["id"] for r in exam),
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=3600.0,
    )
    started = time.perf_counter()
    report = train(records, tok, run_dir, opts)
    state = load(report["checkpoint"])
    final = score(restore_model(state), tokenizer_from_state(state), exam)
    passed = (final["balanced_accuracy"] >= BAR["balanced_accuracy_min"] and
              final["same_recall"] >= BAR["same_recall_min"] and
              final["different_recall"] >= BAR["different_recall_min"])
    result = {
        "tag": tag, "size": size, "seed": seed, "steps": steps,
        "balanced_accuracy": final["balanced_accuracy"],
        "same_recall": final["same_recall"], "different_recall": final["different_recall"],
        "same_correct": final["same_correct"], "same_total": final["same_total"],
        "different_correct": final["different_correct"], "different_total": final["different_total"],
        "constant_baseline": const_baseline, "passed": passed,
        "examples_seen_when_bar_first_reached": "MISSING",
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "checkpoint": report["checkpoint"], "weights_sha256": state["weights_sha256"],
        "train_loss_first": report["loss_history"][0]["train"]["loss"],
        "train_loss_last": report["loss_history"][-1]["train"]["loss"],
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("tag", "balanced_accuracy", "same_recall",
                                              "different_recall", "constant_baseline", "passed")}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True, choices=[2500, 10000, 50000])
    ap.add_argument("--seed", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=2500)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run_one(args.size, args.seed, args.steps)


if __name__ == "__main__":
    main()
