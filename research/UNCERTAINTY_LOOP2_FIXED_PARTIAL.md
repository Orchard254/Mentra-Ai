# Uncertainty loop 2 (fixed) — partial result (2026-11-25)

Status: **seed 27182 complete; seeds 16180 and 43219 still running.** Fixed gates unchanged from
`UNCERTAINTY_LOOP2_PLAN.md`; rehearsal fix from `UNCERTAINTY_LOOP2_FIX_PLAN.md`.

## Seed 27182 (complete)
| Metric | Value | Gate |
|---|---:|---|
| target (two-hop broken-chain, student's own 57 errors) | 1.000 | ≥0.95 PASS |
| three-hop retention | **0.9563** | ≥0.95 PASS |
| abstention retention | 1.000 | ≥0.95 PASS |
| letter delta | +0.0075 | ≤+0.40 PASS |
| **passed** | **True** | — |

## Interpretation (bounded)
- The diagnosed cause was confirmed and fixed: the flawed run (same seed) had three-hop 0.744
  because the rehearsal had category rows but **no three-hop rows**. Adding 1500 three-hop rehearsal
  rows restored it to 0.9563 while keeping the targeted skill at 1.000. This is a real demonstration
  that the rehearsal coverage contract (`TRAINING_METHODOLOGY.md` §1) prevents silent forgetting.
- The margin is narrow (0.9563 vs 0.95); do not round or present as comfortable.
- **Coverage limitation:** the script's retention exams cover only three-hop and abstention. Per
  `UNCERTAINTY_LOOP2_FIX_PLAN.md`, this verdict is bounded — run `scripts/diagnose_checkpoint.py`
  (full battery) before making any general retention claim.
- One seed is never a mechanism (`WORKING_RULES.md` §3). No claim until ≥2/3 seeds pass.

## Governance
Research arm only: no promotion, no ledger write, `c91a3c2d…` frozen, gates unchanged. Raw result:
`C:\Users\orcha\AppData\Local\Temp\opencode\uncertainty2_fixed_out\seed-27182\result.json`.
