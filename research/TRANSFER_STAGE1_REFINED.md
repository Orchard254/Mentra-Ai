# Transfer Stage 1 — refined to reuse the existing three-hop lesson (2026-11-24)

Status: **pre-registered design, NOT RUN.** Replaces the "build a four-hop lesson" step in
`TRANSFER_PROPORTIONAL_PLAN.md`, which needed a taxonomy level that does not exist (parent→
category→superfamily is only 3 links). Rule 3: choose the best design; reuse validated assets.

## Design
Run the SAME existing three-hop lesson (`scripts/three_hop_lesson.py`, 2800 steps, seed 27182,
frozen exam EXAM_SEED) from two already-existing ancestors that BOTH LACK the three-hop skill:
- **More-prior arm:** `5921b1b0…` (category + two-hop = 2 prior lessons) — ALREADY RUN, checkpoints
  in `output/three-hop-v1/`.
- **Less-prior arm:** `5093732c…` (category only = 1 prior lesson) — needs one new ~43 min run.

CORRECTION: an earlier draft used `c91a3c2d…` as the more-prior arm, but that checkpoint IS the
three-hop student — retraining a skill it already mastered is not acquisition of a new skill, so
that comparison was invalid. Both arms must not yet know the taught skill.
Both get identical new-lesson data, steps, seed, and exam. Measure acquisition curves (the lesson's
`run.json` has `loss_history` at steps 0/560/1120/1680/2240/2800 with development loss; for an
accuracy curve I will add sealed-exact checks at those steps — read-only on saved step checkpoints,
no retraining). Compare steps to reach 95% of each arm's final sealed accuracy.

## Why this is a valid cheap falsifier
- Same lesson, same data, same seed → the only difference is the CONTENT/AMOUNT of prior training.
- The arms do NOT have matched total prior cost (more-prior has 3 lessons, less-prior 2), so this
  is SUGGESTIVE only — it cannot prove transfer (review's caveat preserved).
- If the more-prior arm is NOT faster → negative evidence; do not spend the 22 h matched control.
- If it IS faster → suggestive; proceed to Stage 2 matched control.

## FIXED gates (pre-registered)
- New skill (both arms): sealed ≥0.95 with yes/no ≥0.95; held/broken ≥0.90; termination 1.0.
- Retention (more-prior arm): prior skills ≥0.95, letter Δ ≤ +0.40.
- Transfer: fewer steps to 95%-of-final for the more-prior arm (1 seed → suggestive only).
- No promotion; checkpoints preserved as research; accepted `c91a3c2d…` untouched.

## Cost / mechanism
One new training run (~43 min, the less-prior arm; more-prior arm already exists) plus read-only
scoring of saved step checkpoints. Need a `--parent-checkpoint` override in the three-hop script
(small change: currently hardcodes the accepted student). Accepted student untouched; `--no-ledger`.
