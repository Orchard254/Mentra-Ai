# Additive binding readout — FAILED at fixed gates (2026-11-26)

Pre-registered in `ADDITIVE_BINDING_READOUT_DESIGN.md`; implemented as opt-in module in
`src/mentra/inference/language.py` with 6/6 unit tests passing. Seed 27182, frozen accepted base
`c91a3c2d…`, separate adapter. No promotion.

## Result
| Gate | Value | Verdict |
|---|---:|:---:|
| binding ≥0.90 | 0.4917 (yes-rec 0.192, no-rec 0.792) | FAIL |
| sanity ≥0.95 | 0.5031 | FAIL |
| all per-condition gates (arrangement, chain order, question position) | 0.450–0.533 | FAIL |
| base weights changed | False | PASS |

## Diagnosis (Rule 4 — check the mechanism, not just the score)
- Train accuracy of the trained adapter itself: **0.495** (yes-rate 0.235). It did not even fit its
  own training rows — so this is not merely a generalization failure.
- Linear probe on the frozen feature vectors used by the adapter: **0.604 train / 0.483 held**.
  There is weak train-specific signal but **no generalizable subject→chain information** in the
  frozen hidden states at the positions the readout can read.
- Therefore the pre-registered falsification condition is met: a subject-conditioned readout over
  frozen passage states cannot bind. No gate widened; no capability claimed. The base SHA is
  unchanged and default inference remains byte-identical (unit tests).

## Cross-domain reading
The tRNA analogy required an adapter that reads a codon *it can actually see*. Here the frozen
states carry subject identity (1.000 decodable) but not which chain belongs to it; the adapter has
no readable binding signal. More adapter capacity or epochs is not the evidence-supported move.

## Decision / next step
- Do not promote this adapter; do not claim binding. Keep it as a negative artifact with its SHA.
- The pre-registered falsification says the next step would require **base-level learning** of a
  binding representation (a training-policy/curriculum change, not a new module). That is a
  material change to how the student learns; design it with rationale and fixed gates before any
  run, and keep `c91a3c2d…` frozen and the adapter separate.
- All prior findings stand; a milestone is not the goal.
