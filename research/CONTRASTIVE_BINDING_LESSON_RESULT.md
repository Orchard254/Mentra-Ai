# Contrastive binding lesson — FALSIFIED (2026-11-29)

Preregistration: [`CONTRASTIVE_BINDING_LESSON_PLAN.md`](CONTRASTIVE_BINDING_LESSON_PLAN.md).
Raw per-seed evaluator output: [`CONTRASTIVE_BINDING_LESSON_EVAL_RESULTS.jsonl`](CONTRASTIVE_BINDING_LESSON_EVAL_RESULTS.jsonl).
Accepted student unchanged: `c91a3c2d…`; accepted weights SHA re-verified after the run.
No promotion, no ledger decision, no gate or architecture change.

## Executed recipe

Prerequisites verified before training: category 1.0, two-hop 1.0, three-hop 1.0 against a 0.95 bar.
Three seeds × two arms, 900 steps, λ=0.5, margin=1.0, 31,651–31,667 lesson records per seed,
128-token premises verified, 720 contrastive pairs, matched arm fingerprints and per-candidate
provenance checked before evaluation.

## Correct arm

| Seed | Held | Yes recall | No recall | Condition min | Sanity | Sealed | Train | All prior ≥0.95 | Letter Δ | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 27182 | 0.5000 | 0.0000 | 1.0000 | 0.0000 | 0.2500 | 0.4062 | 0.4375 | true | -0.0774 | FAIL |
| 314159 | 0.5000 | 0.0625 | 0.9375 | 0.0000 | 0.5000 | 0.5000 | 0.5000 | true | -0.0738 | FAIL |
| 271831 | 0.5000 | 0.1250 | 0.8750 | 0.0000 | 0.5312 | 0.5000 | 0.5000 | false | -0.0630 | FAIL |

`threehop_broken` was 1.000 on all correct seeds; `abstain` 0.7917 on seed 271831 caused the
retention gate to fail there. Every other gate failed on every correct seed.

## Random-label control arm

| Seed | Held | All prior ≥0.95 | Pass |
|---|---:|---|---|
| 27182 | 0.5000 | false | FAIL |
| 314159 | 0.5312 | false | FAIL |
| 271831 | 0.5312 | false | FAIL |

## Paired adjudication

| Measure | Value |
|---|---|
| Correct mean held | 0.5000 |
| Control mean held | 0.5208 |
| Correct beats control | 0 / 3 |
| `correct_supports_mechanism` | false |
| Verdict | **FAIL**, `correct_seed_passes=0/3` |

## Interpretation

The explicit answer-sequence margin did not create subject-specific selection. Held accuracy stayed
at 0.50, yes-recall collapsed to 0.00–0.125 (an almost unconditional "no"), condition accuracy was
0.000 on every seed, and even training accuracy was 0.4375–0.500 — the model did not memorize the
drills. The correct arm was no better than the random-label control and lost the mean comparison,
so no gain can be attributed to the relationship signal. This matches the earlier auxiliary-binding
failure signature rather than the earlier promise of a margin effect.

No new learning capability is claimed. The result is preserved as a negative artifact; no retry
with tuned steps or λ was run, and no evaluation failure was used as teaching data.
