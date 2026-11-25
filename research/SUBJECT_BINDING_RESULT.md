# Subject-to-chain binding experiment — FAILED at fixed gates (2026-11-25)

Pre-registered in `SUBJECT_BINDING_DESIGN.md`, corrected per review (`368d726e`), owner-approved.
Seed 27182, 2800 steps, 4644 s wall. Research arm, no promotion, `c91a3c2d…` frozen.

## Result
| Gate | Value | Verdict |
|---|---:|:---:|
| sealed ≥0.95 + per-class ≥0.95 | 0.8854 (yes 0.908, no 0.863) | FAIL |
| held ≥0.90 (unseen subjects/labels/phrasings) | 0.9250 (yes 1.000, no 0.850) | PASS |
| held-same-form ≥0.90 | 0.8781 | FAIL |
| broken ≥0.90 | 0.4688 | FAIL |
| **binding ≥0.90** | **0.5042** (yes 0.675, no 0.333) | **FAIL** |
| sanity ≥0.95 | 0.7688 (yes 0.750, no 0.787) | FAIL |
| prior retention ≥0.95 | two-hop 1.000, category 1.000, all others 1.000 | PASS |
| letter Δ ≤+0.40 | +0.0222 | PASS |

## Per-condition breakdown (review requirement — no aggregate hiding)
- arrangement: block 0.5083 (yes 0.700 / no 0.317), interleaved 0.5000 (0.650 / 0.350)
- question position: pos0 0.400, pos1 0.383, pos2 0.617, pos3 0.617
- chain order: a1first 0.5083, a2first 0.5000

The binding exam is at chance regardless of arrangement, question position, or chain order. The
counterbalancing fixes worked — no positional shortcut remains — but the student still cannot bind
a subject to its own chain. The systematic yes-bias (0.675 vs 0.333) shows it answers from a
global prior, not from the passage structure.

## Interpretation
- This falsifies the data-only path decisively: fresh subjects and labels, counterbalanced block
  and interleaved facts, balanced question positions, exact four-query passages, full rehearsal —
  and binding remains chance. The equality code exists (probe 0.877 > shuffle 0.594) but is not
  bound to subjects in a multi-chain context.
- The sanity control degraded to 0.7688 (previous single-chain runs 0.9281). Training on two-chain
  passages interfered with the simpler single-chain format; prior skills remain intact.
- No gate widened; one decisive failure stops this line.

## Decision / next step
No further data-only lesson. A binding mechanism (decision-path / subject-indexed readout) would be
an architecture-level change requiring documented rationale and explicit owner direction. Record,
present, and await direction. No promotion; `c91a3c2d…` frozen.
