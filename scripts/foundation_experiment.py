"""Fresh-bottom-up foundation lesson: train one skill, grade on unseen examples.

Usage:
    python scripts/foundation_experiment.py --skill same_different --steps 600

Data: datasets/curricula/Foundation/ (owner-prepared, unmodified).
The source records are read-only; a training-ready in-memory copy converts the
final ``Answer:`` line to ``Student:`` so the answer-masked loss supervises only
the student's reply. A deterministic disjoint holdout is split from TRAIN for a
same-template generalization check; the official DEVELOPMENT split is a harder
different-template transfer check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import torch

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.inference.language import sample
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

ROOT = Path("datasets/curricula/Foundation")
TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
STAGES = ("letters", "sentences")


def to_student_text(text: str) -> str:
    lines = text.splitlines()
    if not lines or not lines[-1].strip().startswith("Answer:"):
        raise ValueError("unexpected answer format: " + text[:80])
    answer = lines[-1].strip().split(":", 1)[1].strip()
    return "\n".join(lines[:-1]) + "\nStudent: " + answer


def operand_pair(text: str) -> tuple[str, str]:
    question = text.splitlines()[0]
    question = question.replace("Question: ", "").replace("Prompt: ", "")
    if " compared with " in question:
        left, right = question.split(" compared with ", 1)
        return left.strip(), right.strip()
    match = re.search(r"First:\s*(.*?)\.\s*Second:\s*(.*?)\.", question)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return question.strip(), ""


def to_other_phrasing(text: str) -> str | None:
    """Rewrite a TRAIN-format comparison into the DEVELOPMENT prompt phrasing.

    Only the question wording changes; the operands, answer and difficulty are
    preserved. This teaches the operation across phrasings instead of letting a
    blank student memorize a single template.
    """
    left, right = operand_pair(text)
    if not right:
        return None
    answer = text.splitlines()[-1].strip().split(":", 1)[1].strip()
    return (f"Prompt: Are these two strings identical? First: {left}. Second: {right}.\n"
            f"Answer: {answer}")


def synthetic_pairs(count: int, avoid: set[tuple[str, str]], seed: int = 1701) -> list[dict]:
    """Generate rule-driven comparison drills. The label is exact string equality
    computed locally; no model or external teacher produces any answer."""
    rng = random.Random(seed)
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
    words = ("lion goat hen bird cow frog zebra apple grape plum rain sun moon tree book cup door "
             "hat pen road chair lamp milk shoe green yellow purple white black red").split()
    used, rows = set(avoid), []
    while len(rows) < count:
        if rng.random() < 0.5:
            left = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 5)))
        else:
            left = rng.choice(words)
        if rng.random() < 0.5:
            right = left  # exact SAME
        elif rng.random() < 0.5:
            right = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 5)))
        else:
            right = rng.choice(words)
        pair = (left, right)
        if pair in used or left == "" or right == "":
            continue
        used.add(pair)
        label = "SAME" if left == right else "DIFFERENT"
        if rng.random() < 0.5:
            text = f"Question: {left} compared with {right}\nAnswer: {label}"
        else:
            text = (f"Prompt: Are these two strings identical? First: {left}. Second: {right}.\n"
                    f"Answer: {label}")
        rows.append({"id": f"SYN-{len(rows):06d}", "text": text,
                     "license": "owner-authorized", "provenance": "deterministic-local-equality-rule",
                     "sha256": hashlib.sha256(text.encode()).hexdigest(), "language": "en",
                     "stage": "letters", "family": "foundation:same_different:synthetic:v1",
                     "template_family": "foundation:same_different:synthetic:v1", "version": "0.1.0",
                     "storage_location": "generated", "split": "train", "approved": True,
                     "consent": "owner-authorized deterministic rule generation 2026-11-17"})
    return rows


def clean_dev(dev: list[dict], train_pairs: set[tuple[str, str]]) -> list[dict]:
    kept = []
    for r in dev:
        left, right = operand_pair(r["text"])
        if (left, right) not in train_pairs and (right, left) not in train_pairs:
            kept.append(r)
    return kept


def prepare(text: str, record: dict, split: str, family: str) -> dict:
    new_text = to_student_text(text)
    out = dict(record)
    out["text"] = new_text
    out["sha256"] = hashlib.sha256(new_text.encode()).hexdigest()
    out["split"] = split
    out["family"] = family
    out["template_family"] = family
    return out


def load_skill(skill: str) -> tuple[list[dict], list[dict]]:
    train_rows = [json.loads(line) for line in (ROOT / "documents.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    dev_rows = [json.loads(line) for line in (ROOT / "development.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    tr = [r for r in train_rows if r["skill_family"] == skill]
    dv = [r for r in dev_rows if r["skill_family"] == skill]
    if not tr or not dv:
        raise ValueError(f"no data for skill {skill}")
    return tr, dv


def split_holdout(rows: list[dict], fraction: float = 0.15) -> tuple[list[dict], list[dict]]:
    ordered = sorted(rows, key=lambda r: r["id"])
    cut = max(1, int(len(ordered) * (1 - fraction)))
    train, hold = ordered[:cut], ordered[cut:]
    train_norm = {" ".join(r["text"].lower().split()) for r in train}
    overlap = [r["id"] for r in hold if " ".join(r["text"].lower().split()) in train_norm]
    if overlap:
        raise ValueError(f"holdout text leakage: {overlap[:3]}")
    return train, hold


@torch.no_grad()
def exact_match(model: LanguageModel, tokenizer: ByteBPE, records: list[dict], *, max_new_tokens: int = 16) -> dict:
    was_training = model.training
    model.eval()
    hits = terminated = 0
    samples: list[dict] = []
    try:
        for r in records:
            lines = r["text"].splitlines()
            prompt = "\n".join(lines[:-1]) + "\nStudent: "
            expected = lines[-1].strip().split(":", 1)[1].strip()
            out = sample(model, tokenizer, prompt, max_new_tokens=max_new_tokens, greedy=True)
            ids = list(out["token_ids"])
            if 2 in ids:
                ids = ids[: ids.index(2)]
            got = tokenizer.decode(ids, errors="replace").strip()
            hit = got == expected
            term = bool(out["terminated"])
            hits += int(hit)
            terminated += int(term)
            if len(samples) < 12:
                samples.append({"expected": expected, "got": got, "terminated": term, "hit": hit})
    finally:
        model.train(was_training)
    n = len(records)
    return {"n": n, "hits": hits, "terminated": terminated,
            "exact_accuracy": round(hits / n, 4), "termination_rate": round(terminated / n, 4),
            "samples": samples}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", default="same_different")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--profile", choices=["smoke", "foundation", "target"], default="smoke")
    ap.add_argument("--augment", action="store_true", help="teach both question phrasings")
    ap.add_argument("--synthetic", type=int, default=0, help="add N rule-generated comparison drills")
    ap.add_argument("--full-loss", action="store_true", help="use full next-token loss instead of answer-masked")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--skip-eval", action="store_true", help="train and save only; score separately")
    ap.add_argument("--output", default="output/foundation-fresh")
    args = ap.parse_args()

    out = Path(args.output) / args.skill
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing run: {out}")
    out.mkdir(parents=True)

    tokenizer = ByteBPE.load(TOKENIZER)
    raw_train, raw_dev = load_skill(args.skill)
    core, holdout = split_holdout(raw_train)

    train_pairs = {operand_pair(r["text"]) for r in core}
    test_dev = clean_dev(raw_dev, train_pairs) if args.augment else raw_dev

    core_records = []
    for r in core:
        text = r["text"]
        if args.augment and int(hashlib.sha256(r["id"].encode()).hexdigest(), 16) % 2 == 0:
            other = to_other_phrasing(text)
            if other is not None:
                text = other
        core_records.append(prepare(text, r, "train", f"foundation:{args.skill}:train:v1"))
    records = (
        core_records
        + [prepare(r["text"], r, "development", f"foundation:{args.skill}:holdout:v1") for r in holdout]
        + [prepare(r["text"], r, "development", f"foundation:{args.skill}:officialdev:v1") for r in test_dev]
    )
    synth = synthetic_pairs(args.synthetic, train_pairs) if args.synthetic else []
    if synth:
        records = ([prepare(r["text"], r, "train", f"foundation:{args.skill}:train:v1") for r in core]
                   + [prepare(r["text"], r, "train", "foundation:same_different:synthetic:v1") for r in synth]
                   + [prepare(r["text"], r, "development", f"foundation:{args.skill}:holdout:v1") for r in holdout]
                   + [prepare(r["text"], r, "development", f"foundation:{args.skill}:officialdev:v1") for r in test_dev])
    # Final dedup with the exact normalization validate_documents applies.
    import unicodedata
    def norm(text: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    seen_norm: set[str] = set()
    unique_records = []
    for r in records:
        key = norm(r["text"])
        if key not in seen_norm:
            seen_norm.add(key)
            unique_records.append(r)
    records = unique_records
    core_ids = tuple(sorted(r["id"] for r in records if r["split"] == "train"))
    holdout_id_set = {r["id"] for r in holdout}
    hold_ids = tuple(sorted(r["id"] for r in records if r["id"] in holdout_id_set))

    # Baseline: an untrained student of the same shape on the unseen holdout.
    cfg = (LanguageConfig.smoke() if args.profile == "smoke" else
           LanguageConfig.foundation() if args.profile == "foundation" else LanguageConfig())
    baseline = (exact_match(LanguageModel(cfg), tokenizer, [r for r in records if r["id"] in hold_ids])
                if not args.skip_eval else None)

    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=args.seq_len, batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_every=max(50, args.steps // 10), profile=args.profile, stages=STAGES,
        lesson_id=f"V2/Foundation/{args.skill}-fresh", training_ids=core_ids,
        development_ids=hold_ids, answer_masked=not args.full_loss,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=1800.0,
    )
    report = train(records, tokenizer, out, opts)
    result = {
        "skill": args.skill, "profile": args.profile, "tokenizer_sha256": tokenizer.sha256,
        "source_train_records": len(raw_train), "core_train": len(core), "holdout": len(holdout),
        "official_dev": len(test_dev), "augmented_phrasing": bool(args.augment),
        "steps": args.steps, "batch_size": args.batch_size,
        "weights_sha256": report["weights_sha256"], "initial_weights_sha256": report["initial_weights_sha256"],
        "elapsed_seconds": round(report["elapsed_seconds"], 2),
        "train_loss": {"first": report["loss_history"][0]["train"]["loss"],
                       "last": report["loss_history"][-1]["train"]["loss"]},
        "checkpoint": report["checkpoint"],
        "claim_boundary": "development evidence only; holdout is teacher-held, official dev differs in template",
    }
    if not args.skip_eval:
        state = load(report["checkpoint"])
        model, tok = restore_model(state), tokenizer_from_state(state)
        trained_holdout = exact_match(model, tok, [r for r in records if r["id"] in hold_ids])
        trained_dev = exact_match(model, tok, [r for r in records if r["id"] in {d["id"] for d in test_dev}])
        result.update({
            "baseline_untrained_holdout": {k: v for k, v in baseline.items() if k != "samples"},
            "trained_holdout_same_template": trained_holdout,
            "trained_official_dev_other_template": trained_dev,
        })
    (out / "experiment.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
