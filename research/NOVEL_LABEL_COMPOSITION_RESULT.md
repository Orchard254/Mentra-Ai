# Novel-label composition lesson — FAILED at fixed gates (2026-11-25)

Status: **negative result.** Pre-registered in `NOVEL_LABEL_COMPOSITION_LESSON_PLAN.md`
(`284387d5`, `73353c9e`, `2c8173a7`). Seed 27182 only; **≥2/3 not met**. Research arm only, no
promotion, no ledger write, `c91a3c2d…` frozen. Gates unchanged.

## Result (seed 27182, 2800 steps, 3175 s wall)
| Gate | Value | Verdict |
|---|---:|:---:|
| sealed_novel ≥0.95 (per-class ≥0.95) | 0.4625 (yes-rec **0.008**, no-rec 0.917) | FAIL |
| held_novel ≥0.90 (held-out labels AND phrasings) | 0.4688 (yes-rec 0.013) | FAIL |
| held_novel_sameform ≥0.90 | 0.4688 | FAIL |
| broken_novel ≥0.90 | 0.8667 | FAIL |
| all prior-skill retention ≥0.95 | 1.000 / 0.9938 / 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | PASS |
| letter Δ ≤+0.40 | +0.0114 | PASS |

**All six new-skill gates failed; retention and letter gates passed.**

## Diagnosis (Rule 4 — checked before calling it a learning limit)
Read-only check on the resulting checkpoint:
- 8/8 **trained** novel-label pairs answered exactly right (yes and no).
- 4/8 held-label pairs: every answer was `no.` (yes-recall ≈0).

So the model learned the trained label strings exactly but could not apply the chain rule to a
**different novel label vocabulary** — the same signature as the earlier read-only failures
(`NATIVE_REASONING_PROBE_RESULT.md`, `IN_CONTEXT_COMPOSITION_RESULT.md`): near-chance aggregate
driven by an always-"no" shortcut on unfamiliar strings. This is memorization of label pairs, not
a broken harness: the smoke ran end-to-end, training rows are perfect, and retention is intact.

## Honest reading
- This closes the "teach novel-label composition with the proven recipe" attempt for this vocabulary
  size (12 train triples × 30 entities). More label diversity or a different learning intervention
  would be a **new pre-registered experiment**, not a mid-run tweak.
- Consistent with cognigraph decision #1158 (pointer v2) and the relation-learning synthesis: fixed
  string pools produce memorization; generalization requires a split by the right unit.
- The student still generalizes composition over **unseen nonce entities** with trained labels
  (accepted three-hop 3/3); it does **not** generalize over unseen label vocabularies.

## Decision
- Do not run seeds 16180/43219 of this design — one seed already fails decisively and the design
  cannot pass ≥2/3 without changing the recipe.
- Do not widen gates or reframe as success. No promotion. `c91a3c2d…` frozen.
- General knowledge-driven QA and novel-label composition remain unestablished.

## Supersedes
`NOVEL_LABEL_COMPOSITION_LESSON_PLAN.md` remains the pre-registration; this is its verdict.
