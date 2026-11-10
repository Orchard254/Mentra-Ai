# Mentra V25 — prospectively locked neural shadow-composition study

**2026-11-10, research only, draft PR #26.** This protocol is committed BEFORE using the reserved five native-neural seeds. Results from V24, earlier V25 synthetic diagnostics and V25 native DEVELOPMENT seeds 53501–53503 were inspected beforehand and cannot be counted as prospective independent V25 confirmation.

## Scientific question and boundaries

Does an **evidence-triggered expansion of an already engineered rule family** recover useful heldout predictions on two-clause combinations, with zero extra wrong answers compared with the unchanged V24 learner and no regression on previously learned one-clause skills? Can a strict all-hypotheses safeguard reduce errors without destroying usefulness?

Every seed trains one real PyTorch native `MentraLM` OR source on 48 distinct supervised states (80 AdamW steps ×32 presentations), then a separate 42-parameter XOR expert on 40 train/8 validation states (≤160 steps ×16). Both freeze before the new skill task. The V24 learner has 401 fixed hypotheses (unchanged/3/4-literal single conjunction). New V25 shadow candidates are **13,133 unique finite 64-state truth tables**, including 5-literal conjunctions and pairwise OR of two 3-literal conjunctions; these are supplied by research code, **not discovered** through architecture learning. The backoff uses this bank only when the V24 rule family is empty, ≥3 distinct current labels disagree with the original frozen operator, and all surviving shadow rules agree on a new input. If V24 already predicts, its answer is untouched, including existing errors. No raw labeled rows, source training replay, unseen query coordinates, or new neural weights enter the V25 correction logic; a 64-bit observed-state mask and fixed candidate bitsets persist.

## Prespecified arms and evidence budget

1. `v24_active`: unchanged original V24 active 401-hypothesis rule patch.
2. `shadow_strict_active`: same V24 queries and predictions, additionally withholds any answer not unanimous over all consistent shadow candidates; never adds an answer.
3. `backoff_active`: same V24 active query sequence; accepts legacy predictions unchanged, adds only evidence-gated shadow-consensus answers where the old family is falsified.
4. `backoff_fixed`: same candidate bank and thresholds as backoff active but nonadaptive V24 fixed query schedule assuming old-skill-consistent hypothetical answers.

All receive matched **12 ordinary labeled, 40 unlabeled available witness, exactly 20 teacher-answer witness** states, plus 12 future heldout states whose coordinates and labels are never exposed before the query process. Partitions depend only on seed and replicate, not teacher rule/case/labels. Teacher constructs hidden guard rules separately. Six guard replicates share one seed's trained source/expert and are **correlated**. CPU process time per trial is recorded; matching 32 teacher labels is not equal computational effort.

Eight full controls must be scored: `UNCHANGED`, `TRIPLE_EXCEPTION`, `FOUR_EXCEPTION`, `FIVE_EXCEPTION`, `TWO_TRIPLE_EXCEPTIONS`, `ONE_FALSE_WITNESS`, `COHERENT_FALSE`, `POST_CERT_DRIFT`. A coherent dishonest teacher or post-certification drift gives the exact same visible evidence as an unchanged task; no general truth/drift detection can be claimed.

## Locked independent fresh study

Fresh seeds **53601, 53602, 53603, 53604, 53605** (no substitutes, exclusions or reruns presented as additional independent replicates). Exact matrix: **5 seeds ×6 guards ×8 cases ×4 policies =960 trial records**. Each case-policy has 30 guard trials ×12 =360 possible heldout predictions. Report both answered and wrong; zero coverage is not proof of rule mastery.

Prospectively fixed gates:
1. **Real neural prerequisite:** ≥4/5 sources and experts have 64/64 finite-domain accuracy, all source/expert fingerprints unchanged in all 960 records, zero old-target-label rehearsal during correction. Retain failures.
2. **Compositional utility:** `backoff_active` gets ≥260/360 correct possible `TWO_TRIPLE_EXCEPTIONS`, ≥20/30 structurally supported family-expansion decisions, and ≥170 more correct possible than `v24_active`; else the primary two-rule usefulness gate FAILS.
3. **Incremental non-regression/safety:** V25 backoff must leave *every* existing non-null V24 active predicted value unchanged in matched trials (by design); therefore on `TWO_TRIPLE_EXCEPTIONS` V25 may have **no more confident wrong answers than V24**. Explicitly report and fail if either fails; this gate is **not** zero overall wrong answers or broad out-of-class safety.
4. **Old-skill retention:** on UNCHANGED, TRIPLE_EXCEPTION and FOUR_EXCEPTION, `backoff_active` must match V24 active prediction count, correct count and wrong count for the same seeded cases. Also require ≥300/360 correct possible on UNCHANGED and ≥300/360 on TRIPLE (FOUR coverage separately, no imposed 100% mastery).
5. **Strong fixed-policy comparison:** compare `backoff_active` against `backoff_fixed` on identical 32-label/candidate budgets, per independent neural seed. Do **not** claim adaptive superiority unless active produces ≥40 more correct pooled TWO_TRIPLE+TRIPLE+FOUR predictions, no more wrong, with ≥4/5 seed-level wins. A tie explicitly means NO_ACTIVE_OVER_FIXED_ADVANTAGE.
6. **Strict shadow usefulness tradeoff:** report unchanged-skill correct coverage. If below ≥260/360, strict safety has a **utility FAIL** even if it avoids all modeled structural errors. No standalone safety certification from abstention.
7. **False witness/out-of-family/deception/drift:** require 0 confidently wrong and no false structural-gap decisions for ONE_FALSE_WITNESS. For FIVE_EXCEPTION, TWO_TRIPLE, COHERENT_FALSE and POST_CERT_DRIFT, score every wrong, abstention and false confident claim. A single confidently wrong in an unknown, deceptive or drifting case fails the relevant general-safety claim, regardless of the primary usefulness result.
8. **Cost and reproducibility:** publish full trial records or a checksum-verifiable lossless archive, exact source/expert train steps and labels, 32 current-label uses per trial, candidate-count and CPU-process measurements. Compare computation, not labels alone; pretraining counts in cumulative cost. Do not claim declining marginal cost, shared-neural-weight forgetting prevention or language understanding.

## Pre-score executable integrity locks

| Path | Exact original locally tested Git blob SHA-1 |
|---|---|
| `mentra/shadow_adequacy.py` | `57d05da6244383f0b1402759c46b5befdb351366` |
| `mentra/shadow_adequacy_study.py` | `7820494c561a3abce607b531665d60f7719717a3` |
| `tests/test_shadow_adequacy.py` | `d6595fd0097198f25ee5562cfa1aea587fcd0915` |
| `mentra/rule_patch.py` | `aab5d96fa68327a0c88881886586e616ac92f314` |
| `mentra/blind_partitions.py` | `8483475101d3e028b58f8e8e45b2a62c91111946` |
| `mentra/blind_reuse_study.py` | `983ff350e6112365c5c89d03a1366331f2336a82` |
| `mentra/model.py` | `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed` |
| `mentra/neural_concept_bridge.py` | `7d2082dd7660aa1275960b69fd4798e6b71ba518` |
| `mentra/neural_capacity_reuse.py` | `7f9bffa61873c9b9e262e02cf603519747de7d3b` |

**Development already inspected:** three real native model seeds 53501–53503, 576 trial decisions, 59/59 local scoped tests. On TWO_TRIPLE, V24 31 correct /36 answered /5 wrong vs V25 backoff active 199 correct /204 answered /5 wrong; 15/18 structural gaps supported. Strict shadow UNCHANGED only 8/216 correct possible, versus backoff/V24 208/216. These numbers informed the above thresholds. Development raw UTF-8 JSON SHA256 `31779ce0622a5a2fba0a2a5a7951af16cf1dbaf3ead84693025f160138584937`. Development is not confirmatory evidence.

## Execution ordering

First commit and read back this protocol plus all nine exact source blobs; re-run all 59 scoped tests with original native model and required dependencies. **Only then** use reserved seeds exactly once:

`PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.shadow_adequacy_study --phase fresh --output docs/research/NATIVE_SHADOW_COMPOSITION_V25_FRESH_RESULTS_2026-11-10.json`

If running per seed due to infrastructure limits, use unchanged locked functions and report. Publish raw SHA256, all failed/passed gates and actual costs. Full original repository CI remains unrun unless separately verified. Never edit previous study outcomes or Foundation thresholds. **Keep PR #26 draft/unmerged.**
