# Mentra V0.11a — Post-hoc sentence-format difficulty audit

**Research diagnostic only; no new training, weights, or checkpoint promotion.** Official stable model remains V0.3.

## Objective

Explain why V0.10 validation generally scored zero complete four-answer sentences, while the final-test formats produced noticeably higher scores. We evaluated the **unchanged, already-selected V0.10 model weights** from seeds 1012 and 1013 for both ordinary and contrastive arms, separating scores by existing validation and final-test sentence templates.

This is **post-hoc analysis of already exposed tests**. Its results cannot be used to tune or select another model. The next experiment needs new held-out structural families.

## Protocol

For each selected checkpoint, regenerate the deterministic V0.10 dataset from the same seed and retain its original validation/test split. Partition `make_dataset(seed)[0][stage]['groups']` by format position, then evaluate all four existing `NEW_SKILLS` with `mentra.order_curriculum.evaluate` for each subset. Each template has 24 lexical pairs in two counterfactual event orders, or **48 distinct rendered sentences** per model. Four previously selected models yield 192 sentence-format observations. Tests are correlated across structures and models.

The diagnostic ran locally on CPU in **5.64 seconds** without updates. Raw breakdown: `reports/diagnostic_v0.11_format_difficulty.json` (local research artifact, not part of ordinary Git history).

## Whole-sentence four-of-four exact results

| Template / split | Ordinary 1012 | Contrastive 1012 | Ordinary 1013 | Contrastive 1013 | Total |
|---|---:|---:|---:|---:|---:|
| Validation: `At 1 {a1} {b1}; at 2 {a2} {b2}.` | 0/48 | 0/48 | 0/48 | 0/48 | **0/192 (0.0%)** |
| Validation: `{a1} {b1} followed by {a2} {b2}.` | 1/48 | 0/48 | 0/48 | 0/48 | **1/192 (0.5%)** |
| Final: `{a1}:{b1}; later {a2}:{b2}.` | 19/48 | 23/48 | 8/48 | 9/48 | **59/192 (30.7%)** |
| Final: `Pair {a1} {b1}, then {a2} {b2}.` | 3/48 | 3/48 | 0/48 | 2/48 | **8/192 (4.2%)** |

These results reproduce the existing aggregated full-sentence totals: ordinary 1012 **1/96 validation** and **22/96 final**; contrastive 1012 **0/96 validation** and **26/96 final**; ordinary 1013 **0/96 validation** and **8/96 final**; contrastive 1013 **0/96 validation** and **11/96 final**.

### Per-role failure examples

- On validation `At 1 ...; at 2 ...`, the contrastive seed-1012 model answered **0/48** first-actor questions but **38/48** last-action questions. High last-action ability did not imply a consistent four-way rule.
- On validation `... followed by ...`, that model answered **36/48** last-actor questions but just **2/48** last-action questions.
- On final `...; later ...`, the same model was far more balanced: first actor **41/48**, last actor **33/48**, first action **44/48**, last action **39/48**.

## Interpretation and decision

**Verified:** Performance is highly format-dependent. The more favorable final-test numbers were driven disproportionately by one specific `...; later ...` construction, not by stable mastery across unseen syntax.

**Hypothesis, not verified:** Familiar punctuation or event delimiters may be acting as a shortcut; the training data contained colon-separated event examples. The audit does not isolate which features cause this effect.

**Decision:** Do not scale model size or purchase GPU training as a remedy. The next experiment must define **fresh, untouched**, pre-registered validation/test structure families, balance format difficulty and require minimum per-family complete-sentence performance in addition to aggregate measures. Do not reuse V0.10 validation or final-format examples for V0.11 checkpoint selection. Continue preserving old skill retention and original V0.3 official weights.

**Workflow:** Preserve V0.10 full-history archives in ChatGPT Library; do not create another full archive for this no-training diagnostic. Research documentation belongs in GitHub; only new checkpoint outputs warrant incremental artifact backup.
