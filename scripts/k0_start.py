"""Begin K0 foundational literacy from the accepted warm-up parent.

K0 material is a prose corpus, so its development metric is held-out next-token
loss (not exact-match Q&A). Uses the native continuation path with 15% replay.

Usage:
    python scripts/k0_start.py <parent_checkpoint.pt>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mentra.artifacts.language import load, restore_model
from mentra.data.documents import load_documents, windows
from mentra.evaluation.language import next_token_metrics
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from foundation_experiment import TOKENIZER, load_skill, prepare, split_holdout

K0 = Path("datasets/curricula/english/pp1_pp2_foundational_literacy_v0.6.0/documents.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parent")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--output", default="output/k0-foundation")
    args = ap.parse_args()

    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)

    tokenizer = ByteBPE.load(TOKENIZER)
    parent_state = load(args.parent)
    k0 = load_documents(K0)
    k0_train = [r for r in k0 if r["split"] == "train"]
    k0_dev = [r for r in k0 if r["split"] == "development"]
    if not k0_train or not k0_dev:
        raise SystemExit("K0 corpus missing train/development split")

    # Replay sources from the accepted warm-up lesson.
    p_skill = "same_different"
    p_train_raw, _ = load_skill(p_skill)
    p_core, _ = split_holdout(p_train_raw)
    replay = [prepare(r["text"], r, "train", f"foundation:{p_skill}:train:v1") for r in p_core]

    records = replay + k0_train + k0_dev
    replay_ids = tuple(sorted(r["id"] for r in replay))
    new_ids = tuple(sorted(r["id"] for r in k0_train))
    dev_ids = tuple(sorted(r["id"] for r in k0_dev))
    origin = {**parent_state, "replay_ids": replay_ids, "retention_ids": (),
              "parent": {"sha256": parent_state["weights_sha256"],
                         "weights_sha256": parent_state["weights_sha256"],
                         "lesson_id": parent_state.get("lesson_id"),
                         "path": args.parent}}

    before = next_token_metrics(restore_model(parent_state),
                                windows(k0_dev, tokenizer, 128, split="development"))
    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=128, batch_size=4, learning_rate=1e-3,
        eval_every=100, profile=parent_state["config"]["profile"],
        stages=("letters", "sentences", "stories"),
        lesson_id="V2/K0/foundational-literacy", training_ids=new_ids,
        development_ids=dev_ids, answer_masked=False,
        allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=1800.0,
    )
    report = train(records, tokenizer, out, opts, _continuation=origin)
    after = next_token_metrics(restore_model(load(report["checkpoint"])),
                               windows(k0_dev, tokenizer, 128, split="development"))
    result = {
        "stage": "K0 foundational literacy (begin)", "parent_checkpoint": args.parent,
        "checkpoint": report["checkpoint"], "step": report["step"],
        "weights_sha256": report["weights_sha256"],
        "k0_train_docs": len(k0_train), "k0_dev_docs": len(k0_dev),
        "replay_docs": len(replay),
        "heldout_loss_before": round(before["loss"], 4),
        "heldout_loss_after": round(after["loss"], 4),
        "improved": after["loss"] < before["loss"],
        "claim_boundary": "K0 corpus development metric only; not a mastery exam",
    }
    (out / "k0.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
