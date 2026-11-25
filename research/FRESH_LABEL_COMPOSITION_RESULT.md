# Fresh-label-per-step lesson — FAILED at fixed gates (2026-11-25)

Status: **negative under fixed gates**, seed 27182 only. Pre-registered in
`FRESH_LABEL_COMPOSITION_PLAN.md` (`24dce949`, `d0f5b4b2`). Research arm, no promotion,
`c91a3c2d…` frozen. Gates unchanged.

## Result (2800 steps, 3563 s wall, weights `b81cb9cb…`)
| Gate | Value | vs fixed-vocab lesson | Verdict |
|---|---:|---:|:---:|
| sealed ≥0.95 (per-class ≥0.95) | 0.8667 (yes 0.833, no 0.900) | 0.4625 | FAIL, large gain |
| held ≥0.90 (unseen phrasings) | 0.725 (yes 0.500, no 0.950) | 0.4688 | FAIL |
| held-same-form ≥0.90 | 0.850 (yes 0.850, no 0.850) | 0.4688 | FAIL, close |
| broken ≥0.90 | 0.4444 | 0.8667 | FAIL, regression |
| all prior retention ≥0.95 | 1.000 / 0.9938 / 1.000 ×5 | intact | PASS |
| letter Δ ≤+0.40 | +0.0733 | — | PASS |

## What the failure actually is (Rule 4/6 — diagnose, not blame)
Fresh labels removed the fixed-pool lookup: the student now learns a partially label-invariant
comparison (sealed 0.8667 vs 0.4625; held-same-form 0.850), so H0's prediction that data diversity
helps was **partly right**. Two distinct, measured deficits remain:
1. **Phrasing generalization:** held-same-form 0.850 but held (two unseen third-fact phrasings)
   0.725, with yes-recall collapsing to 0.500. This is the known template-coverage failure
   (`RELATION_LEARNING_RESEARCH_SYNTHESIS.md`): I trained with only **3** third-fact forms while the
   proven recipe requires cover-balanced templates with ≥2 held out.
2. **Broken-chain tracking:** 0.4444 (all-"no" rows). My broken rows were `no`-only, not balanced
   minimal pairs, so the student learned "use the stated superfamily" and cannot suppress it when
   the fact is about a different category. The proven recipe requires broken-chain **pairs**.

So this is an incomplete application of the recipe, not a new machine limit and not grounds to widen
gates. The fixed-label lesson also failed; fresh labels are a genuine improvement but insufficient
alone.

## Decision
- Do not run seeds 16180/43219 of this design — one decisive gate failure stops the line.
- No gate widened, no promotion. Accepted `c91a3c2d…` frozen.
- If continued, the next design must implement the **full** recipe in one coherent pass: more train
  templates with ≥2 held out, balanced broken-chain minimal pairs, fresh labels, static preflight,
  full coverage contract. Pre-register before any run. Avoid another partial-implementation revisit.
