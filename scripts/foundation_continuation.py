"""Continue the accepted foundation student onto one new lesson with 15% replay.

Usage:
    python scripts/foundation_continuation.py <parent_checkpoint.pt> --skill matching

The new lesson starts from the parent's native weights, never fresh weights.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mentra.artifacts.language import load
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from foundation_experiment import (
    STAGES, TOKENIZER, exact_match, load_skill, prepare, split_holdout,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parent")
    ap.add_argument("--skill", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--profile", default="foundation")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--output", default="output/foundation-continuation")
    args = ap.parse_args()

    out = Path(args.output) / args.skill
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)

    tokenizer = ByteBPE.load(TOKENIZER)
    parent_state = load(args.parent)
    parent_cfg = parent_state["config"]
    if parent_cfg["profile"] != args.profile:
        raise SystemExit(f"parent profile {parent_cfg['profile']} != {args.profile}")

    # Rebuild the parent lesson records so replay/retention sources resolve.
    p_skill = parent_state.get("lesson_id", "same_different-fresh").split("/")[-1].replace("-fresh", "")
    p_train_raw, p_dev_raw = load_skill(p_skill)
    p_core, p_hold = split_holdout(p_train_raw)
    parent_train = [prepare(r["text"], r, "train", f"foundation:{p_skill}:train:v1") for r in p_core]
    parent_dev = [prepare(r["text"], r, "development", f"foundation:{p_skill}:holdout:v1") for r in p_hold]

    # New lesson records.
    n_train_raw, n_dev_raw = load_skill(args.skill)
    n_core, n_hold = split_holdout(n_train_raw)
    new_train = [prepare(r["text"], r, "train", f"foundation:{args.skill}:train:v1") for r in n_core]
    new_dev = [prepare(r["text"], r, "development", f"foundation:{args.skill}:holdout:v1") for r in n_hold]
    new_official = [prepare(r["text"], r, "development", f"foundation:{args.skill}:officialdev:v1") for r in n_dev_raw]

    records = parent_train + parent_dev + new_train + new_dev + new_official
    old_ids = tuple(sorted(r["id"] for r in parent_train))
    retention_ids = tuple(sorted(r["id"] for r in parent_dev))
    new_ids = tuple(sorted(r["id"] for r in new_train))
    hold_ids = tuple(sorted(r["id"] for r in n_hold))
    official_ids = tuple(sorted(r["id"] for r in n_dev_raw))

    origin = {**parent_state, "replay_ids": old_ids, "retention_ids": retention_ids,
              "parent": {"sha256": parent_state["weights_sha256"],
                         "weights_sha256": parent_state["weights_sha256"],
                         "lesson_id": parent_state.get("lesson_id"),
                         "path": args.parent}}

    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=128, batch_size=8, learning_rate=args.lr,
        eval_every=max(50, args.steps // 10), profile=args.profile, stages=STAGES,
        lesson_id=f"V2/Foundation/{args.skill}-continued", training_ids=new_ids,
        development_ids=hold_ids, answer_masked=False,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0,
    )
    report = train(records, tokenizer, out, opts, _continuation=origin)

    # Score new skill and parent retention, all on unseen examples.
    from mentra.artifacts.language import restore_model, tokenizer_from_state
    state = load(report["checkpoint"])
    model, tok = restore_model(state), tokenizer_from_state(state)
    new_hold = exact_match(model, tok, [r for r in records if r["id"] in hold_ids], max_new_tokens=12)
    new_off = exact_match(model, tok, [r for r in records if r["id"] in official_ids], max_new_tokens=12)
    parent_ret = exact_match(model, tok, [r for r in records if r["id"] in retention_ids], max_new_tokens=12)
    def strip(x):
        return {k: v for k, v in x.items() if k != "samples"}

    result = {
        "skill": args.skill, "parent_checkpoint": args.parent,
        "checkpoint": report["checkpoint"], "step": report["step"],
        "weights_sha256": report["weights_sha256"],
        "initial_weights_sha256": report["initial_weights_sha256"],
        "replay_ids_count": len(old_ids), "new_skill_holdout": strip(new_hold),
        "new_skill_other_phrasing_dev": strip(new_off),
        "parent_retention_unseen": strip(parent_ret),
        "gate": {"holdout_exact_min": 0.75, "termination_min": 1.0,
                 "parent_retention_min": 0.70},
        "claim_boundary": "development evidence; continuation from accepted warm-up parent",
    }
    (out / "continuation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
