"""Positive-transfer acquisition test (LEARNING_CONTRACT §74). Diagnostic only.

Does prior curriculum learning make a NEW skill faster to acquire from the same
data? Two arms, identical target data/seed/steps/hardware:
  A: accepted student (has prior skills)
  B: fresh foundation-initialized student (scratch control)
Compare held-out accuracy curves and steps-to-95%. Report prior teaching cost
separately so the claim stays narrow. Neither arm touches the ledger.
Usage: python scripts/positive_transfer_test.py --steps 3000
Output: output/positive-transfer
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.curriculum.planner import accepted
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train

from kicd_stage_qualified import exam

import frequency_crossed_roles as fc
import role_generalization as rg
from semantic_roles import NOUNS as SR_NOUNS
from theme_composition import THEMES

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
LEDGER = Path("output/academy/ledger")
OUT = Path("output/positive-transfer")


def doc(ident: str, text: str, split: str) -> dict:
    return {
        "id": ident, "text": text, "license": "owner-authorized",
        "consent": "Owner-authorized original deterministic exercises 2026-11-21.",
        "provenance": "positive_transfer_v1", "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "language": "en", "stage": "sentences", "split": split,
        "family": f"ptt:{split}:v1", "template_family": f"ptt:{split}:v1",
        "version": "1.0.0", "storage_location": f"output/positive-transfer/data/{split}.jsonl",
        "approved": True, "answer_prefix": "",
    }


def make_target(seed: int, n: int) -> tuple[list[dict], list[dict]]:
    """Novel target: role selection on unseen nouns, crossed noun frequency."""
    rng = random.Random(seed)
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    # TRAIN pairs from taught vocabulary only.
    held_set = set(rg.DEV_WORDS)
    train_vocab = [w for w in SR_NOUNS + vocab if w not in held_set]
    train_pairs = fc.build_pairs(train_vocab, n, seed + 1)
    train_rows = []
    for a, b in train_pairs:
        passage = f"The {a} chased the {b}."
        train_rows.append(doc(f"ptt-train-{len(train_rows):06d}",
                              f"{passage} Who chased the {b}?\nThe {a}.", "train"))
        train_rows.append(doc(f"ptt-train-{len(train_rows):06d}",
                              f"{passage} Who did the {a} chase?\nThe {b}.", "train"))
    # Held-out exam uses nouns never in the target TRAIN set.
    held = list(rg.DEV_WORDS)
    exam_rows = []
    for _ in range(n // 10):
        h = rng.choice(held)  # held-out noun is ALWAYS the answer
        common = rng.choice(sorted(fc.FREQUENT))  # frequent noun is the patient/distractor
        passage = f"The {h} chased the {common}."
        exam_rows.append(doc(f"ptt-dev-{len(exam_rows):06d}",
                             f"{passage} Who chased the {common}?\nThe {h}.", "development"))
    return train_rows, exam_rows


def run_arm(name: str, parent_state: dict | None, records: list[dict], opts: LanguageOptions,
            out: Path, held: list[dict]) -> dict:
    arm_out = out / name
    arm_out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    kwargs = {}
    if parent_state is not None:
        kwargs["_continuation"] = {
            **parent_state, "replay_ids": (), "retention_ids": (),
            "parent": None,
        }
    report = train(records, ByteBPE.load(TOKENIZER), arm_out, opts, **kwargs)
    elapsed = time.perf_counter() - started
    curve = []
    for cp in sorted(arm_out.glob("step-*.pt")):
        step = int(cp.stem.split("-")[1])
        st = load(cp)
        m, t = restore_model(st), tokenizer_from_state(st)
        res = exam(m, t, held, max_new_tokens=40)
        curve.append({"step": step, "accuracy": res["exact_accuracy"]})
    first95 = next((c["step"] for c in curve if c["accuracy"] >= 0.95), None)
    return {"arm": name, "elapsed_seconds": round(elapsed, 1), "curve": curve,
            "steps_to_95": first95, "final_weights": report["weights_sha256"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--target-pairs", type=int, default=1200)
    ap.add_argument("--threshold", type=float, default=0.95)
    args = ap.parse_args()

    if OUT.exists():
        raise SystemExit(f"refusing to overwrite: {OUT}")
    OUT.mkdir(parents=True)

    parent = accepted(LEDGER)
    pstate = load(Path(parent["checkpoint"]))
    train_rows, held = make_target(42, args.target_pairs)
    records, seen, texts = [], set(), set()
    for r in train_rows + held:
        key = " ".join(r["text"].casefold().split())
        if r["id"] in seen or key in texts:
            continue
        seen.add(r["id"])
        texts.add(key)
        records.append(r)

    plan = {
        "schema": "mentra-positive-transfer-v1",
        "parent_lesson": parent["lesson_id"], "parent_weights": parent["weights_sha256"],
        "target": "role selection on unseen nouns, frequency-crossed, both question directions",
        "train_rows": len(train_rows), "held_out_rows": len(held),
        "held_out_rows_after_dedup": len([r for r in records if r["id"] in {h["id"] for h in held}]),
        "steps": args.steps, "threshold": args.threshold,
        "arms": {"A": "accepted student", "B": "fresh foundation initialization"},
        "note": "diagnostic only; neither arm is promoted; prior teaching cost reported separately",
        "confound_caveat": ("Arm B is a fresh foundation model that cannot produce the answer format "
                            "(verified: emits '?' repeatedly). Beating it is a NECESSARY but NOT SUFFICIENT "
                            "condition for positive transfer: a win may reflect basic output-format/format "
                            "competence, not reusable representations. A rigorous claim needs a matched "
                            "control with equal format competence but without the relevant prior skill. "
                            "This experiment can only establish that the prior curriculum helps at all."),
    }
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    held_ids = {r["id"] for r in held}
    train_ids = {r["id"] for r in train_rows}
    kept_train = [r["id"] for r in records if r["id"] in train_ids]
    kept_held = [r for r in records if r["id"] in held_ids]
    opts = LanguageOptions(
        total_steps=args.steps, sequence_length=64, batch_size=8,
        learning_rate=1.5e-4, eval_every=max(100, args.steps // 10),
        profile="foundation", stages=("sentences",),
        lesson_id="V2/diagnostic/positive-transfer",
        training_ids=tuple(kept_train),
        development_ids=tuple(r["id"] for r in kept_held),
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=3600.0,
    )
    a = run_arm("A_prior", pstate, records, opts, OUT, kept_held)
    b = run_arm("B_scratch", None, records, opts, OUT, kept_held)

    result = {
        "plan": plan, "arm_A_prior": a, "arm_B_scratch": b,
        "positive_transfer": (a["steps_to_95"] is not None and
                              (b["steps_to_95"] is None or a["steps_to_95"] < b["steps_to_95"])),
        "steps_saved": (None if a["steps_to_95"] is None or b["steps_to_95"] is None
                        else b["steps_to_95"] - a["steps_to_95"]),
        "prior_teaching_cost": {"note": "ARM A inherited the full accepted curriculum; "
                                         "its prior examples/steps are NOT included in arm A elapsed seconds. "
                                         "See ledger lineage for inherited cost."},
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"positive_transfer": result["positive_transfer"],
                      "steps_saved": result["steps_saved"],
                      "A_curve": a["curve"], "B_curve": b["curve"]}, indent=2))


if __name__ == "__main__":
    main()
