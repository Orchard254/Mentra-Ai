"""READ-ONLY follow-up audit of the 9 eq_scale runs.

No training. No optimizer steps. No ledger or checkpoint writes. Loads each saved
checkpoint and scores it on:
  A) 400-item balanced exam of NEW pairs built from that run's TRAIN symbols,
     with pairs never seen in that run's training data;
  B) 400-item deterministic sample of that run's OWN training items.
Also reports the final training loss + any logged loss curve, and for each of the
20 held-out symbols: whether it is a single token, and how many times it occurs in
that run's training text.

Output: output/eq_scale/AUDIT.json + AUDIT.md only.
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.inference.language import sample
from mentra.tokenization.bpe import ByteBPE

from eq_scale_experiment import (
    TEMPLATES, EXAM_TEMPLATES, TRAIN_POOL, HELD_POOL, make_pair, score,
)

OUT = Path("output/eq_scale")
BASE_TOK = ByteBPE.load("runs/fresh-academy-v2/tokenizer.json")


def norm(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def parse_pair(text):
    q = text.splitlines()[0]
    if q.startswith("Question: "):
        left, right = q[len("Question: "):].split(" compared with ")
        return left, right
    if q.startswith("Prompt: "):
        m = re.search(r"First: (.*?)\. Second: (.*?)\.", q)
        if m:
            return m.group(1), m.group(2)
    if q.startswith("Compare "):
        m = re.search(r"Compare (.*) and (.*)\. Same\?", q)
        if m:
            return m.group(1), m.group(2)
    m = re.search(r"(.*) versus (.*)\. Write SAME or DIFFERENT\.", q)
    if m:
        return m.group(1), m.group(2)
    return None, None


def reconstruct_train(size, seed, tag):
    """Rebuild the exact TRAIN rows used by the run (same seeds + global dedup)."""
    half = size // 2
    tr = []
    for lab, s in (("SAME", 1000 + seed), ("DIFFERENT", 2000 + seed)):
        rng = random.Random(s)
        rows, seen = [], set()
        i = 0
        while len(rows) < half:
            a, b = make_pair(rng, TRAIN_POOL, lab)
            text = TEMPLATES[i % len(TEMPLATES)].format(a=a, b=b, lab=lab)
            i += 1
            key = " ".join(text.casefold().split())
            if key in seen:
                continue
            seen.add(key)
            rows.append({"text": text})
        tr += rows
    seen = set()
    tr = [r for r in tr if not (norm(r["text"]) in seen or seen.add(norm(r["text"])))]
    random.Random(seed).shuffle(tr)
    return tr


def build_new_pair_exam(seed, tag, train_pairs, train_norm, count=400):
    """Balanced exam of new (a,b) pairs from TRAIN symbols, never in training."""
    rng = random.Random(60000 + seed)
    out, seen = [], set()
    i = 0
    half = count // 2
    labels = ["SAME"] * half + ["DIFFERENT"] * half
    random.Random(seed).shuffle(labels)
    while len(out) < count:
        lab = labels[len(out)]
        a, b = make_pair(rng, TRAIN_POOL, lab)
        if (a, b) in train_pairs:
            continue
        text = EXAM_TEMPLATES[i % len(EXAM_TEMPLATES)].format(a=a, b=b, lab=lab)
        i += 1
        key = norm(text)
        if key in seen or key in train_norm:
            continue
        seen.add(key)
        out.append({"text": text, "id": f"NEWP-{tag}-{len(out):06d}"})
    return out


def main():
    import sys
    only = None
    if "--tag" in sys.argv:
        only = sys.argv[sys.argv.index("--tag") + 1]
    audit = []
    for size in (2500, 10000, 50000):
        for seed in (1, 2, 3):
            tag = f"n{size}_s{seed}"
            if only and tag != only:
                continue
            rd = OUT / tag
            result = json.loads((rd / "result.json").read_text())
            manifest = json.loads((rd / "manifest.json").read_text())
            run = json.loads((rd / "run.json").read_text())
            state = load(result["checkpoint"])
            model, tok = restore_model(state), tokenizer_from_state(state)

            tr = reconstruct_train(size, seed, tag)
            train_norm_ok = len(tr) == manifest["train_rows"]
            train_pairs = set()
            for r in tr:
                a, b = parse_pair(r["text"])
                train_pairs.add((a, b))
            train_norm = {norm(r["text"]) for r in tr}

            new_exam = build_new_pair_exam(seed, tag, train_pairs, train_norm)
            train_sample = random.Random(seed).sample(tr, min(400, len(tr)))

            new_scores = score(model, tok, new_exam)
            train_scores = score(model, tok, train_sample)
            # exact accuracy on the own-training sample (not the balanced mean)
            exact_hits = 0
            for r in train_sample:
                lines = r['text'].splitlines()
                prompt = '\n'.join(lines[:-1]) + '\nStudent: '
                expected = lines[-1].split(':', 1)[1].strip()
                out = sample(model, tok, prompt, max_new_tokens=16, greedy=True)
                ids = list(out['token_ids'])
                if 2 in ids:
                    ids = ids[:ids.index(2)]
                got = tok.decode(ids, errors='replace').strip()
                exact_hits += int(got == expected)
            train_exact = exact_hits / len(train_sample)

            hist = run["loss_history"]
            curve = [{"step": p["step"], "train_loss": p["train"]["loss"],
                      "development_loss": p["development"]["loss"]} for p in hist]

            # Held-out symbol tokenization + occurrence counts in this run's TRAIN text
            train_text = "\n".join(r["text"] for r in tr)
            held = []
            for c in HELD_POOL:
                ids = BASE_TOK.encode(c)
                held.append({"symbol": c, "single_token": len(ids) == 1,
                             "token_ids": ids, "train_text_occurrences": train_text.count(c)})

            audit.append({
                "tag": tag, "size": size, "seed": seed,
                "train_rows_reconstructed": len(tr),
                "train_rows_match_manifest": train_norm_ok,
                "A_new_pair_exam": {
                    "n": len(new_exam),
                    "balanced_accuracy": new_scores["balanced_accuracy"],
                    "same_recall": new_scores["same_recall"],
                    "different_recall": new_scores["different_recall"],
                },
                "B_own_train_sample": {
                    "n": len(train_sample),
                    "exact_accuracy": train_exact,
                    "same_recall": train_scores["same_recall"],
                    "different_recall": train_scores["different_recall"],
                },
                "final_training_loss": curve[-1]["train_loss"],
                "loss_curve": curve,
                "held_out_symbols": held,
            })
            (OUT / "AUDIT.partial.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
            print(f"DONE {tag}", flush=True)

    (OUT / "AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    lines = ["# Read-only follow-up audit (9 eq_scale runs)", "",
             "| run | A: new-pair bal acc | A: SAME | A: DIFF | B: own-train acc | final train loss | curve pts |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for a in audit:
        lines.append(f"| {a['tag']} | {a['A_new_pair_exam']['balanced_accuracy']:.4f} | "
                     f"{a['A_new_pair_exam']['same_recall']:.3f} | {a['A_new_pair_exam']['different_recall']:.3f} | "
                     f"{a['B_own_train_sample']['exact_accuracy']:.4f} | "
                     f"{a['final_training_loss']:.4f} | {len(a['loss_curve'])} |")
    lines += ["", "Held-out symbol tokenization and per-run train-text occurrence counts are in AUDIT.json.",
              "No training, no optimizer steps, no ledger or checkpoint writes.",
              "MISSING is used for anything not computed."]
    (OUT / "AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
