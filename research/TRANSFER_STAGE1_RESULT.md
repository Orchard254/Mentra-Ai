# Transfer Stage 1 — RESULT (2026-11-24)

Pre-registered in `TRANSFER_STAGE1_REFINED.md` / `TRANSFER_STAGE1_EXECUTION.md`. Same three-hop
lesson, seed 27182, from two ancestors that both LACK three-hop. No promotion, no ledger change.

## Arms
| Arm | prior lessons | sealed | held | broken | passed | dev-loss curve (step 0→2800) |
|---|---:|---:|---:|---:|:---:|---|
| More-prior `5921b1b0…` | 2 (category+two-hop) | 1.000 | **0.988** | 1.000 | PASS | 0.007 → 0.0004 (clean descent) |
| Less-prior `5093732c…` | 1 (category) | 1.000 | **0.881** | 1.000 | FAIL (held<0.90) | 0.013 → 0.019 (flat/noisy) |

## Honest reading (SUGGESTIVE ONLY)
- The more-prior arm learned the new three-hop skill better (held 0.988 vs 0.881, clean loss
  descent vs flat). This is consistent with positive transfer from prior lessons.
- BUT the arms have UNMATCHED total prior cost (2 lessons vs 1), so this cannot prove transfer —
  extra exposure/format practice could explain it. The reviewer's caveat is preserved verbatim.
- Both arms reached sealed 1.0 — the difference is in held-out generalization and optimization
  stability, not raw mastery.
- No gate widened: the less-prior arm genuinely failed the pre-registered held ≥0.90.

## What this means / next
- Transfer remains UNMEASURED in the strict sense (no matched-cost control). Stage 2 (~22 h full
  matched control) is the only way to establish it.
- Both arms' checkpoints preserved as research; accepted student `c91a3c2d…` frozen; adapter separate.
- Milestone ≠ goal. Do not claim "transfer demonstrated" from this.
