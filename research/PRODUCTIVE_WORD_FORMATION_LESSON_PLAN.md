# Preregistered lesson — productive word formation V1 (2026-11-30)

**Status:** preregistered before execution. Training-policy lesson from accepted `c91a3c2d…`;
no architecture, tokenizer, gate or accepted-checkpoint change.

## Capability

Teach reusable English derivational morphology (`teach → teacher`) and test it on unseen real and
invented roots. Dataset: `datasets/curricula/word_formation/` (train 912, development 378, sealed 600).

## Training policy

- Parent: accepted `c91a3c2d…`; frozen 4,096-ID tokenizer; foundation profile.
- Current lesson: all 912 word-formation TRAIN rows.
- Rehearsal: all development rows plus the parent's declared retention rows; `replay_ids=()`.
- Optimizer: AdamW, learning rate 1.5e-4, betas (.9,.95), weight decay .1, clip 1.0, 2,800 steps,
  sequence length 64, batch size 8, eval every 250, answer-masked.
- New sources use the frozen tokenizer with round-trip verification.
- Seeds: 27182, 314159, 271831. No promotion; no ledger write.
- Control: one matched arm with the same data and steps but random root-to-word pairings.

## Fixed gates (declared before running)

Per seed: sealed comprehension ≥0.90; sealed generation ≥0.90; yes/no recall ≥0.95; all nine prior
skills ≥0.95; parent letter-loss increase ≤+0.40. Line gate: ≥2/3 seeds pass. Promotion requires
all three seeds and the line gate, plus a canonical decision with gates re-verified. No gate
widening; no promotion on a partial pass; `c91a3c2d…` frozen on any failure.

## Execution

Canonical runner: `scripts/run_word_formation_lesson.py`. It runs 3 seeds × 2 arms through the
canonical continuation path, rewrites word-formation answer targets in the control arm by swapping
derived words, evaluates sealed comprehension and generation plus prior retention, and reports
without writing to the ledger or promoting. It refuses to overwrite existing candidates.

## Honest limit

Direct generation of heldout words requires token IDs that may never have been emitted by the
accepted student. The dataset contains direct generation targets, so this lesson can teach them.
Whether the tied output head can emit them is part of the measured result, not an assumed outcome.
No external inference-time rule or lookup table may be used.
