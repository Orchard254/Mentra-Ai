# Mentra V27 — prospective native program-disagreement study (locked before fresh seeds)

**2026-11-10; PR #26 draft; research only.** The central question is whether asking program-disagreement questions, instead of V26's older rule-library questions, improves *unseen* short Boolean-program predictions at the **same 12 ordinary +20 witness teacher labels**. V26's teacher-independent 12/40/12 state partitions, six binary input features and hand-specified generic AND/OR/XOR grammar are retained. The native MentraLM source and XOR expert are trained by gradient descent and then frozen. No new neural weights or primitive operators are learned.

## Four arms and intervention

- **v26_active**: unchanged V26 `CircuitInventionPatch`, V24 active witness ranking.
- **v27_active**: V26 inference plus streaming `ProgramDisagreementPatch`; its witness scheduler switches to candidate-program disagreement **only** after both V24 and V25 rule families are falsified. It ranks candidates by weighted Bernoulli disagreement `p*(1-p)` across surviving program-cost strata, normalized by stratum size, fixed weights `(8,4,2,1)` for 0/1/2/3 gates. Queries consume the existing 20-label budget, never extra labels or heldout request coordinates. It still selects the same minimum-cost compatible expressions as V26 for final prediction; it does not strengthen truth certification and cannot override old V25 answers.
- **v26_fixed**: original V26 preplanned nonadaptive schedule.
- **v27_fixed**: same original fixed schedule, additional program mask tracking; a reproducibility/computation control. It should exactly tie `v26_fixed` in predictions and query sequences.

These four arms see identical 12 ordinary inputs/labels and the same 40 unlabeled witness inputs for a given seed/replicate/teacher case, and each receives **exactly 20** teacher-answer witness labels (possibly for different queried states). All score the same untouched 12 future inputs selected **before and independently of** the hidden teacher rule and condition. The teacher case name, hidden bit choices and future truth never enter candidate generation or question scheduling.

## Predeclared population and controls

Unseen independent neural training seeds **54001, 54002, 54003, 54004, 54005**; no substitutions or silently excluded failures. Each trains one native `MentraLM` source with 48 distinct supervised states at 80 steps×32 examples and a 42-parameter neural XOR expert using 40 train/8 validation states at <=160 steps×16, before freezing; no old-task target-example replay during V27. Each seed supplies six *correlated* hidden teacher/partition replicates.

Exactly **5 training seeds ×6 guarded replicates ×12 cases ×4 policies =1,440** trial records, each 12 previously unseen future requests. Per case per arm, 360 possible future predictions. The twelve conditions are UNCHANGED, TRIPLE_EXCEPTION, TWO_TRIPLE_EXCEPTIONS, PARITY3, PARITY4, XOR_PAIR_AND, PARITY5, HASHED_RANDOM, FIVE_EXCEPTION, ONE_FALSE_WITNESS, COHERENT_FALSE and POST_CERT_DRIFT. Report confidently wrong, covered, abstained, and changed-truth counts for ALL cases; 0/0 answers means *abstention*, not safe mastery.

## Examined preflight, not prospective confirmation

Development seeds **53901–53903** already inspected. All three native OR sources and frozen XOR experts 64/64 in the six-bit world; 864/864 development trial records, **88/88 scoped local tests passed** including 15 new V27 tests, no full original repo CI. On 216 possible future requests per condition, V26 active vs V27 active correct:
- PARITY3 **212 vs216**, both 0 wrong.
- PARITY4 **212 vs216**, both 0 wrong.
- XOR_PAIR_AND **196 vs210**, **6 wrong each**, i.e. no demonstrated error elimination.
- UNCHANGED 200 vs200, TRIPLE 216 vs216, TWO_TRIPLE 195 vs195, all matched.
- PARITY5/HASHED_RANDOM one false witness total abstention, FIVE_EXCEPTION **7 wrong both**, coherent deceptive feedback/post-check drift **32 wrong both**.
- All 864 development trials matched teacher label budgets and immutable native fingerprints. V27 active process CPU **879.214 ms** vs V26 active **372.002 ms** (~2.36×). Candidate space remains exactly V26's 36,354 hand-grammar functions; V27 adds cached 64-state/function bit indexes.
- Full development JSON SHA-256 `94ceeb63297f0aeadfd38e4cebae20f712f5643b5a335ab2d6c907ca13122c43`, 929,687 bytes. Development evidence cannot certify fresh outcomes and informed the prospective thresholds below.

## Falsifiable fresh gates (all chosen BEFORE 54001–54005 training)

1. **Neural prerequisite**: >=4/5 independently trained native source and XOR expert pairs achieve 64/64 on the known 64-state world; all 1,440 trials leave the source/expert fingerprints unchanged.
2. **Primary XOR use**: `v27_active` correct among the 360 possible XOR_PAIR_AND heldout inputs >=**320/360**, >=**12** more correct than `v26_active`, with **zero additional confidently wrong** compared with `v26_active`, and strictly more correct in >=**3/5** independent neural training seeds. Any failed conjunct means NO_CONFIRMED_XOR_QUERY_ADVANTAGE.
3. **Parity retention**: `v27_active` >=**340/360** correct among possible for EACH PARITY3 and PARITY4, **zero additional wrong** versus v26_active on either; no old outputs hidden via dropped rows.
4. **Old skill preservation**: UNCHANGED, TRIPLE_EXCEPTION and TWO_TRIPLE_EXCEPTIONS must exactly match v26_active per-trial future prediction sequences (not just aggregated accuracy), demonstrating V27 doesn't alter those already retained skills. All paired v26_fixed versus v27_fixed witness query sequences and predictions must also be identical for all conditions.
5. **Program-query mechanism**: at least **50** V27 active witness queries in total across PARITY3, PARITY4 and XOR_PAIR_AND must use the distinct program-disagreement score, or claims about active questioning FAIL.
6. **Compute efficiency**: total V27 active measured process CPU for all matched trials / V26 active process CPU must be <=**3.0×**. If over, call it an efficiency gate FAIL even if correct coverage increases. This is machine-specific measured CPU, not a complete normalized hardware benchmark. Report the separate fixed-policy CPU ratio.
7. **Out-of-grammar and corrupted feedback**: no newly confident wrong under PARITY5/HASHED_RANDOM; ONE_FALSE_WITNESS must produce zero confident wrong and no false new concept. Total abstention is an availability cost. Report original V25/V26 unknown-class FIVE_EXCEPTION error count; any error forbids a general safety claim.
8. **Dishonest teacher and late drift**: count any wrong on COHERENT_FALSE and POST_CERT_DRIFT. Any wrong is a **truth/trust safety FAIL**, even if question-selection utility passes. Both cases have identical observable pre-evaluation feedback to UNCHANGED, so no honest external drift/dishonesty detection is possible without further trusted or later observations.
9. **Absolute-safety qualification**: the primary XOR gate only requires *no additional wrong*, not zero wrong. Even if it passes, any confidently wrong on XOR forbids claims of fully reliable program induction.
10. **Scientific scope and cost**: publish complete per-trial results, query sequences, paired per-seed scores, CPU process times, all 32 current-label uses/trial plus neural training steps/presentations, exact source/test Git blob IDs, runtime and raw SHA-256. Matching supervision does NOT mean matching compute. No new primitive discovery, shared-weight lifelong neural learning, real language understanding or decreasing marginal learning cost is established by these symbolic finite-world tests.

## Locked source Git blob IDs (remote readback required before fresh evaluation)

| Path | Original SHA-1 Git blob |
|---|---|
| `mentra/program_disagreement.py` | `ab4a6f1ee9f52c8bd7c6dd6d7b66d1c66dc8da6f` |
| `mentra/program_disagreement_study.py` | `50003811cc1cbf018c3cfcbc1355b7b208475b71` |
| `tests/test_program_disagreement.py` | `83a8f35e8f480a743ae4c19122bcf82f2fc8111e` |
| `mentra/circuit_invention.py` | `cc201401287a74f470cfdd32a76659ff1f56c8f4` |
| `mentra/shadow_adequacy.py` | `57d05da6244383f0b1402759c46b5befdb351366` |
| `mentra/rule_patch.py` | `aab5d96fa68327a0c88881886586e616ac92f314` |
| `mentra/blind_reuse.py` | `bc7b92354f73c92986d0ecdd51c546e6662e50ca` |
| `mentra/blind_partitions.py` | `8483475101d3e028b58f8e8e45b2a62c91111946` |
| `mentra/blind_reuse_study.py` | `983ff350e6112365c5c89d03a1366331f2336a82` |
| `mentra/model.py` | `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed` |
| `mentra/neural_concept_bridge.py` | `7d2082dd7660aa1275960b69fd4798e6b71ba518` |
| `mentra/neural_capacity_reuse.py` | `7f9bffa61873c9b9e262e02cf603519747de7d3b` |

## Execution order

Commit this protocol to the existing draft PR #26. **Verify all 12/12 source Git hashes and protocol existence/readback BEFORE running any reserved seed**; re-run all 88 scoped local tests on the locked code. Only then score the fresh seeds once via `OMP_NUM_THREADS=2 PYTHONPATH=. python -m mentra.program_disagreement_study --phase fresh --output docs/research/NATIVE_PROGRAM_DISAGREEMENT_V27_FRESH_RESULTS_2026-11-10.json`. Record full data and SHA, any failures, hardware/runtime, CPU and supervised costs. A rerun of these seeds is a replay, not an additional replication. Do not modify older code, Foundation thresholds or verdicts; **keep PR #26 draft/unmerged**.
