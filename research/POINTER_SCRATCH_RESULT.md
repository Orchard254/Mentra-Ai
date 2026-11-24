# Scratch pointer/copy falsification — RESULT (2026-11-24)

Pre-registered in `POINTER_SCRATCH_PLAN.md`, design in `POINTER_V2_DESIGN.md`. Fresh scratch models,
frozen 4096 BPE, pointer reads source positions to emit held-out token IDs. Temp only; no
repo/ledger/checkpoint changes. First harness run invalidated (baseline scorer bug, recorded in
`POINTER_SCRATCH_HARNESS_NOTE.md`); numbers below are from the corrected run.

## Result: MIXED → no commitment (fixed bar not met)
| Arm | Seed | held exact |
|---|---|---:|
| baseline (tied head) | 4321 | 0.000 |
| pointer | 4321 | 0.000 |
| pointer | 777 | **1.000** |
| pointer | 999 | 0.000 |

Bar: ≥0.95 on all 3 seeds → PASS; <0.95 on all → FAIL; otherwise MIXED. Exact = [0,1,0] ⇒ **MIXED**.
**No new lineage. Accepted student `c91a3c2d…` untouched.**

## What the samples show (evidence, not hypothesis)
- Seed 777 (pass): gold `[1089,1206,1257,1099,1114,1146]` → got identical. Full positional copy.
- Seed 4321 (fail): gold `[1029,1199,1005,1225,1199,1216]` → got `[1029,1029,1199,1199,1029,1199]`.
- Seed 999 (fail): gold `[1030,1101,1046,1193,1082,1208]` → got `[1030,1101,1046,1046,1208,1208]`.

Pattern: the first 1–3 tokens are copied correctly, then the pointer **sticks/repeats earlier source
positions** instead of advancing to the next one. It is NOT an inference wiring failure and NOT a
total failure to learn — it is a step-tracking / exposure-bias failure: the query at later answer
positions collapses toward earlier positions.

## Consequences for the diagnosis (important)
- A pointer CAN emit held-out token IDs (seed 777 = 1.0) → the emission ceiling is NOT a hard
  architectural law. It is a mechanism-stability problem, which is a genuine advance over the
  earlier "architectural boundary" framing.
- But a single passing seed is not a mechanism. The honest status remains: no robust mechanism,
  and no lineage.

## Next (already designed, not run)
`POINTER_V2_DESIGN.md`: log loss; report train-pool AND held-pool exact separately (distinguishes
"never learned" from "learned but doesn't generalize"); strengthen the frame (keys from last 2
layers, temperature); fixed bar unchanged plus train-pool ≥0.95 diagnostic. ~21 min CPU, scratch,
read-only. No changes to the accepted lineage.
