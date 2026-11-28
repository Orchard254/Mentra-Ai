# Preregistered contrastive competing-facts binding lesson (2026-11-28)

**Status:** preregistered before execution. Authorized bounded training-policy lesson from accepted
`c91a3c2d…`; no architecture, tokenizer or gate change. Accepted checkpoint stays frozen.

## What this adds (precise statement)

`BINDING_CAPACITY_RESULT.md` falsified ordinary next-token CE on the binding answer format
(train accuracy 0.500). `AUXILIARY_BINDING_RESULT.md` falsified CE on the subject-to-chain
span (0/3 seeds). This lesson adds a **smooth pairwise margin** between the correct and
inverted answer-sequence losses on the same passage:

`L = main_CE + 0.5 * softplus(CE_correct - CE_competing + margin)`

Softmax CE also lowers competing-token probability, so this is **not** a fundamentally new
learning principle or direct supervision of an internal subject-to-chain representation. It
changes the explicit margin and the relative weight of correct versus competing answers.
No new parameters; architecture, tokenizer and inference path are untouched.

## Hypothesis (testable, deliberately narrow)

Can an explicit answer-sequence margin improve subject-specific answer selection beyond
ordinary cross-entropy, without damaging accepted capabilities? The premise that hidden states
carry a subject-indexed signal is **not yet established**: the earlier positive result came from
a first-position-only instrument, and the corrected counterbalanced probe must be evaluated
first. A passing gate would support the margin objective; it would not by itself prove a
dedicated binding circuit or general understanding.

## Training policy

- Parent: accepted `c91a3c2d…`, frozen tokenizer, foundation config; data builders and vocabulary
  isolation reused unchanged from `auxiliary_binding_trainer.py`.
- Main loss: ordinary masked CE on the fixed lesson records (full prior rehearsal, preserved
  15%-class rehearsal composition). Contrastive loss: per-example hinge
  `softplus(CE_correct − CE_competing + margin)` over the answer tokens of matched passage pairs.
- Combined loss `main_CE + λ·contrastive`, λ=0.5, margin=1.0, optimizer AdamW lr 1.5e-4,
  betas (.9,.95), weight decay .1, clip 1.0 — locked V2 baseline.
- Control arm: identical records/steps, but the answer treated as "correct" is a fixed random
  coin flip independent of the true relation (random-label control).
- Seeds: pilot `27182` only; full grid `27182, 314159, 271831`.

## Fixed gates (unchanged bars, declared before running)

Per correct-arm seed: held binding exact ≥0.90; yes recall ≥0.95; no recall ≥0.95; minimum
condition accuracy ≥0.90; sanity ≥0.95; sealed ≥0.95; all prior retention ≥0.95; parent letter
loss increase Δ ≤+0.40. Line gate: correct mean held > control mean and correct beats control on
≥2/3 paired seeds. Promotion requires **all three** correct seeds to pass every per-seed gate,
the line gate, and a canonical decision record with gates re-verified. No gate widening; no
promotion on a partial pass; `c91a3c2d…` frozen on any failure.

## Run scope

Pilot first (1 seed × 2 arms, 300 steps) to verify the mechanism engages without disk exhaustion
or checkpoint corruption. Promotion is impossible on the pilot. Scaling to the full 3-seed grid
requires a distinct, separately reported run. Failures are preserved as evidence; no corrective
teaching from evaluation failures.

## Bounded base-level execution — preregistered 2026-11-28, before running

The corrected counterbalanced probe returned `NOT_ESTABLISHED` at 0/3 splits, so the margin lesson
is **not** being justified by a claimed internal signal. It is a bounded test of a base-level
learning change against the capacity failure (chance even on training rows), using the measured
accelerators from the accepted-lesson history:

- **Prerequisite gate:** parent `c91a3c2d…` must score ≥0.95 on the accepted category, two-hop and
  three-hop exams, verified before any candidate is trained.
- **Recipe:** `auxiliary_binding_trainer.build_training_records` unchanged — balanced counter-
  queried binding rows, block/interleaved arrangements, broken-chain rows, 3,000 hold-back rows,
  full prior rehearsal, vocabulary isolation; 128-token windows with a fail-closed premise check.
- **Change under test:** only the answer-sequence margin
  `main_CE + 0.5·softplus(CE_correct − CE_competing + 1)`. No new parameters, no architecture,
  tokenizer, gate or inference change.
- **Grid:** 3 seeds (`27182, 314159, 271831`) × 2 arms (correct, fixed random-label control),
  900 steps each; six candidates; no candidate is promoted and no ledger decision is written.
- **Adjudication:** unchanged per-seed and line gates from `evaluate_auxiliary_candidates.py`.
  `PASS` requires all three correct seeds to pass every gate and the correct arm to beat control
  on ≥2/3 seeds; any failure is `FAIL` and preserved as evidence. No gate widening, no retry with
  tuned steps or λ, no corrective teaching from evaluation failures.
- **Integrity:** immutable output directory, matched arm fingerprints verified before training,
  per-candidate provenance verified before evaluation, final accepted SHA printed and compared.
