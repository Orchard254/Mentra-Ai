# Proportional transfer test — cost correction + staged design (2026-11-24)

Status: **pre-registered, NOT RUN.** Corrects `TRANSFER_MATCHED_CONTROL_PLAN.md` whose ~6 h estimate
was wrong: at ~0.86 s/step, 11,900 control steps + 2,800 new steps × 2 arms × 3 seeds ≈ **22 h**.
Per Rule 3, choose the best design; do not spend 22 h on a bad estimate.

## Question (unchanged)
Does prior learning make acquiring a NEW closed-set skill faster than a matched control?

## Stage 1 — cheap falsification (~1.5 h, single seed 27182)
Two checkpoints that ALREADY EXIST, so no control curriculum must be built:
- **More-prior arm:** accepted `c91a3c2d…` (category + two-hop + three-hop).
- **Less-prior arm:** accepted ancestor `5921b1b0…` (category + two-hop only).
Both receive the IDENTICAL four-hop lesson (same data, steps, frozen exam, seed 27182).
Compare acquisition curves: steps to reach 95% of final sealed accuracy.
- If the MORE-prior arm is NOT faster → negative evidence; do not build the expensive control.
- If it IS faster → suggestive only; proceed to Stage 2.

This is not a clean matched-cost control (the arms differ in total prior cost), so it cannot prove
transfer — but it is a cheap falsifier that can prevent a 22 h spend.

## Stage 2 — full matched control (only if Stage 1 suggestive, ~22 h)
As pre-registered in `TRANSFER_MATCHED_CONTROL_PLAN.md`: fresh-init control through equal-cost
irrelevant yes/no curriculum with a format-valid gate, 3 seeds, fixed gates, no promotion.

## FIXED gates (both stages, pre-registered)
- New skill: sealed ≥0.95 with yes/no recall ≥0.95; held/broken ≥0.90; termination 1.0.
- Retention (more-prior arm): all prior skills ≥0.95, letter Δ ≤ +0.40.
- Transfer: fewer steps to 95%-of-final on ≥2 of 3 seeds (Stage 1 uses 1 seed, so it is suggestive).
- No promotion; all checkpoints preserved as research; accepted student untouched.

## Notification
Stage 1 is an in-lineage curriculum run (~1.5 h CPU). Owner granted full authorization; notify
before launch. No hosted CI. Accepted `c91a3c2d…` protected.
