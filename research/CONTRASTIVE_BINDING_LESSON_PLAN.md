# Preregistered contrastive competing-facts binding lesson (2026-11-28)

**Status:** preregistered before execution. Authorized bounded training-policy lesson from accepted
`c91a3c2d…`; no architecture, tokenizer or gate change. Accepted checkpoint stays frozen.

## Why this is not a repeat of the falsified lines

`BINDING_CAPACITY_RESULT.md` falsified ordinary next-token CE on the binding answer format
(train accuracy 0.500) and concluded a *genuinely different learning principle* is required.
`AUXILIARY_BINDING_RESULT.md` falsified CE on the subject-to-chain span (0/3 seeds). Both are
absolute token-CE objectives: they only raise the probability of a target token.

This lesson changes the **gradient structure**: a hinge/ranking term explicitly *lowers* the
probability of the competing answer on the same passage. The model is trained to prefer the
queried subject's own answer over the competing subject's answer. No new parameters; the loss uses
the existing tied output head. Architecture, tokenizer and inference path are untouched.

## Hypothesis

The accepted student already carries a subject-indexed superfamily signal in hidden states
(`MULTISUBJECT_PROBE_RESULT_V2.md`, queried 0.5463 vs competing 0.2068 at L2). A contrastive
answer-ranking update will make the ordinary `sample()` inference path use that signal to select
the queried subject's chain when a competing fact is present.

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
