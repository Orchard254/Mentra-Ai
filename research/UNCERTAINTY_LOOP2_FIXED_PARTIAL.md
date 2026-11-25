# Uncertainty loop 2 (fixed) — partial result (2026-11-25)

Status: **seeds 27182 and 16180 complete; seed 43219 still running.** Fixed gates unchanged from
`UNCERTAINTY_LOOP2_PLAN.md`; rehearsal fix from `UNCERTAINTY_LOOP2_FIX_PLAN.md`.

## Seed 27182 (complete)
| Metric | Value | Gate |
|---|---:|---|
| target (two-hop broken-chain, student's own 57 errors) | 1.000 | ≥0.95 PASS |
| three-hop retention | **0.9563** | ≥0.95 PASS |
| abstention retention | 1.000 | ≥0.95 PASS |
| letter delta | +0.0075 | ≤+0.40 PASS |
| **passed** | **True** | — |

## Seed 16180 (complete — FAILED)
| Metric | Value | Gate |
|---|---:|---|
| target | 1.000 | ≥0.95 PASS |
| three-hop retention | **0.9375** | ≥0.95 **FAIL** |
| abstention | 1.000 | ≥0.95 PASS |
| letter delta | +0.0481 | ≤+0.40 PASS |
| **passed** | **False** | — |

So the rehearsal fix is **not yet seed-robust**: 1 of 2 completed seeds passes. The fixed ≥2/3 gate
requires seed 43219 to pass; if it fails, the loop is a negative result and the rehearsal recipe
needs a further evidence-backed change (more three-hop rehearsal / uncertainty anchors), never a
widened gate.

## Interpretation (bounded)
- The diagnosed cause was confirmed and fixed: the flawed run (same seed) had three-hop 0.744
  because the rehearsal had category rows but **no three-hop rows**. Adding 1500 three-hop rehearsal
  rows restored it to 0.9563 while keeping the targeted skill at 1.000. This is a real demonstration
  that the rehearsal coverage contract (`TRAINING_METHODOLOGY.md` §1) prevents silent forgetting.
- The margin is narrow (0.9563 vs 0.95); do not round or present as comfortable.
- **Full-battery check completed** (`scripts/diagnose_checkpoint.py --compare`, seed-27182
  checkpoint `7fa37e074fb0be55`): roles_agent 1.000 (+0.000), roles_patient 1.000 (+0.000),
  verify_twofact 1.000 (+0.000), abstain_familiar 1.000 (+0.017), roles_unseen_noun 0.167 (+0.033),
  roles_capital 0.000 (+0.000). **No skill is below its accepted-parent level** — the two low scores
  are documented open gaps, not regressions. This resolves the coverage limitation noted in
  `UNCERTAINTY_LOOP2_FIX_PLAN.md` for this seed.
- One seed is never a mechanism (`WORKING_RULES.md` §3). No claim until ≥2/3 seeds pass.

## Governance
Research arm only: no promotion, no ledger write, `c91a3c2d…` frozen, gates unchanged. Raw result:
`C:\Users\orcha\AppData\Local\Temp\opencode\uncertainty2_fixed_out\seed-27182\result.json`.
