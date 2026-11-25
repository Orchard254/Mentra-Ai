# Uncertainty loop 2 (fixed rehearsal) — FINAL RESULT (2026-11-25)

Status: **NEGATIVE under the fixed gates.** Pre-registered in `UNCERTAINTY_LOOP2_PLAN.md`;
rehearsal fix in `UNCERTAINTY_LOOP2_FIX_PLAN.md`. Research arm only, no promotion, no ledger write,
`c91a3c2d…` frozen. Gates unchanged (target ≥0.95, ALL prior skills ≥0.95, termination 1.0,
letter Δ ≤+0.40, ≥2/3 seeds).

## All seeds (from `uncertainty2_fixed_out/results.json`)
| Seed | target | three-hop retention | abstain | letter Δ | passed |
|---:|---:|---:|---:|---:|:---:|
| 27182 | 1.000 | **0.9563** | 1.000 | +0.0075 | True |
| 16180 | 1.000 | **0.9375** | 1.000 | +0.0481 | False |
| 43219 | 1.000 | **0.9375** | 0.975 | −0.0406 | False |

**ALL PASS (≥2/3): False — 1/3 seeds.**

## Honest reading
- The targeted skill is fixed on every seed (broken-chain errors chosen by the student's own wrong
  answers → 1.000). So the *uncertainty-guided selection* signal works.
- The fix to the diagnosed cause helped but is **not seed-robust**: adding 1500 three-hop rehearsal
  rows lifted the flawed run's 0.744 to 0.9375–0.9563, still below the fixed 0.95 bar on 2/3 seeds.
  Abstention also dipped to 0.975 on seed 43219.
- Per Rule 1 and `WORKING_RULES.md` §3: do not cherry-pick seed 27182, do not widen the gate, do not
  call this uncertainty-guided learning with full retention. It is a negative result.
- Positive evidence preserved: seed 27182's full battery (`diagnose_checkpoint --compare`) showed no
  skill below the accepted parent. The failure is specifically the narrow three-hop margin, not
  general collapse.

## Next (smallest evidence-supported change, pre-register before running)
The evidence supports **more three-hop rehearsal**, not a different mechanism: the first run had
zero three-hop rows and scored 0.744; 1500 rows gave 0.9375–0.9563. A larger three-hop rehearsal
allocation (or uncertainty-selected anchors from `scripts/rehearsal_selector.py`) is the next
candidate, with the SAME fixed gates and 3 seeds. Do not run until CPU is free and the change is
pre-registered. No promotion from this candidate.

## Supersedes
`UNCERTAINTY_LOOP2_FIXED_PARTIAL.md` (partial, 1 seed) is now historical; this file is the verdict.
