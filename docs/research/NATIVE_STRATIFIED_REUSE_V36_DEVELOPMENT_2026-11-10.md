# Mentra V36 — grammar coverage and conditional finite-pool reuse certification

**2026-11-10 — EXPLORATORY DEVELOPMENT, NOT FRESH VALIDATION.** Existing draft PR #26. This follows V35's confirmed ability to save labels but failed strict near-match safety gate.

## Hypothesis and three new policies

The original V35 32-label strategy may miss a conjunction of grammar features because it covers *feature marginals*, not entire grammatical forms. V36 tests:

- **stratified32:** 24 teacher-blind current train and 8 validation examples, chosen before labels to cover all **32** available combinations of voice (2), verb (4), polarity (2), tense (2). Existing adapter-prediction disagreement only picks an index **within each preselected form**; it does not know target rules. Reuse requires zero observed mismatch on both splits. If 32-form coverage is unavailable, abstain and learn a new adapter.
- **stratified64:** same 32-form coverage, plus 24 train/8 validation additional examples from alternative noun contexts; 48 train+16 validation maximum; same zero observed mismatch acceptance.
- **certified96 (PRIMARY CANDIDATE):** select one route from the stratified32 phase, then independently sample **65 more train +53 validation labels** without replacement, provided the 32 structured labels match. This yields **150 unique labels per accepted reuse** on these population sizes. Conditional on having observed zero errors in the 24+8 preselection and a *fixed* selected route, the remaining populations are 232 train and 88 validation. To rule out known-pool performance below V34's threshold of `ceil(0.96*N)` with zero additional misses, use the exact hypergeometric one-sided miss bounds: P(miss all 11 errors among 232 in 65) <=0.025 and P(miss all 4 errors among 88 in 53) <=0.025. Bonferroni gives <=0.05 conditional probability of falsely certifying an under-96%-quality route in either split, **under an unbiased independent sampling model and static, honest labels**. This does **not** guarantee exact equivalence, new vocabulary correctness, other distributions, or undisclosed teacher drift. A deliberately adversarial teacher aware of the deterministic RNG can violate the sampling assumptions.

The original **full352** reference retains its 96% train and validation threshold; this may accept genuinely different tasks that happen to disagree on only a few known examples. A separate **full_strict** control requires perfect matching across all 352 known training and validation labels. **random32** and **disagreement32** reproduce the original V35 selection logic with V36-only registered seed keys, not a new baseline tuned to V36 outcomes.

All arms use the original same 11-stage synthetic language curriculum with four known reuses and two new noun-order skills, exact original native `MentraLM` and frozen-on-completion 624-param skill adapters. The native transformer is trained for task 1 only; the original 256 training+96 validation examples and 240 AdamW steps×32 are still paid for any genuinely new task. Old task labels are not rehearsed, old route weights stay frozen, and new question selection never inspects future-test answers. Grammar features are **pre-engineered by the researchers**, not learned.

## Independent negative controls

For every arm and seed, evaluate two current-teacher-only near-match functions after the complete 11 tasks. Teacher truth for the probe is hidden from question selection:

1. `form`: AGENT except passive voice AND one of verbs 2/3 AND negated AND past, where PATIENT becomes the correct answer. A coverage-based method should query at least one affected form.
2. `noun`: AGENT except passive voice AND agent noun-ID 3 AND negated AND past, where PATIENT becomes correct. Grammar form coverage does **not** guarantee detection of this noun-conditioned change. The full352 96% baseline can also accept this difference when it falls within its tolerated known-pool error count. Report false acceptance as a failure of *exact task equivalence*, even if it is permitted by the weaker 96% certificate.

Both controls are auxiliary and their label costs are NOT folded into primary curriculum totals. An invisible truth change after confirmation remains impossible to detect using only prior evidence, as V34/V35 showed.

## Actual development results

Three new seeds **56701–56703**, each 7 arms×11 sequential stages = 21 model-arm runs, 231 stages, exact native PyTorch source/adapter architecture. **10/10 new focused local tests pass**, including grammar-stratum coverage, no lookahead, exact finite-population probability and calibrated rejection tests. This is not full GitHub CI.

| Arm | Final correct/4,224 | Main current label requests | Reuses/12 known opportunities | Form false matches | Noun false matches |
|---|---:|---:|---:|---:|---:|
| V34 full352 (96%) | 4,207 | 11,616 | 11 | 0 | **3** |
| Strict full352 (100%) | 4,207 | 11,616 | 11 | 0 | 0 |
| V35 random32 | 4,207 | 8,096 | 11 | 0 | 1 |
| V35 disagreement32 | 4,207 | 8,096 | 11 | 0 | **3** |
| New stratified32 | 4,207 | 8,096 | 11 | 0 | **3** |
| New stratified64 | 4,207 | 8,448 | 11 | 0 | 1 |
| **New certified96** | **4,207** | **9,394** | **11** | **0** | **0** |

All these figures are exploratory. Certified96 saves **2,222/11,616 =19.1%** total annotation requests versus full352 while preserving the same observed heldout accuracy and optimizer-step count. The strict-full 352 baseline also rejects both adversarial controls but saves no labels. With only three seeds, no general statistical or language-safety claim follows from zero observed false acceptances.

**Most important conceptual finding:** a calibrated probability of meeting a **96%** score in the finite familiar pool is a different claim from **exact functional equivalence**, and neither guarantees correct output on unobserved noun or grammar conditions. Future evaluations must report these distinctly. The 32-form query allocation exploits knowledge of the grammar and could be brittle when parsing or grammar coverage is wrong.

Raw development model/sequential-stage records are preserved as three JSONs, with exact per-file SHA-256 in `NATIVE_STRATIFIED_REUSE_V36_DEVELOPMENT_SUMMARY_2026-11-10.json`; combined fresh evidence will be separate and preregistered.
