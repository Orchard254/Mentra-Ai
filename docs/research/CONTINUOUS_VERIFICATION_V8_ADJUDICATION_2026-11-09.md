# Mentra V8 — budgeted continuous verification: five-seed adjudication

**Date: 2026-11-09. Verdict: SUPPORTED_ONLINE_REVISION_FEASIBILITY_PASS; RISK_POLICY_SUPERIORITY_NOT_DEMONSTRATED; TRUST_SAFETY_FAIL.**

This is a CPU-only, synthetic three-bit action model, NOT general causal understanding, natural language learning or shared-neural continual learning. The experiments are correctly called **feasibility**, not a verified breakthrough.

## Integrity, protocol and execution

- V8 protocol `CONTINUOUS_VERIFICATION_V8_PREREG_2026-11-09.md`, the exact implementation, teacher-only study, and V8 tests were committed to draft PR #26 and verified against their **locally tested Git blob IDs before running** reserved public seeds **20601–20605**. Earlier development seeds 20501–20503 were used for design and are not additional confirmation.
- The same predeclared eight scenarios × two policies × five fresh seeds generated **80/80 trial records, no exclusions, no code edits after scoring**. Every trial has 48 sequential two-action query opportunities, and the same seed fixes its request stream under both policies.
- **72/72 isolated local unit tests passed before and after scoring**: 19 V8, 18 V7, 18 V6, 17 V5. Python standard-library research slice uses a lightweight test-only `mentra/__init__.py` shim. **Original entire Mentra checkout, its native PyTorch imports, CI, and neural training were NOT run.**
- The full locally produced **790,700-byte** per-tick JSON `CONTINUOUS_VERIFICATION_V8_FRESH_RESULTS_2026-11-09.json` has SHA-256 **`96d80b796577e3cec5adcd2f311d84e309ee1d693eae476ea88aa6771e6f09c5`**. The GitHub file `CONTINUOUS_VERIFICATION_V8_FRESH_SUMMARY_2026-11-09.json` preserves all 80 cases' per-seed correct/wrong/coverage/extra-action/revision figures as a **compact derivative**; it is **not** the complete per-tick raw JSON. The raw file can be reproduced from the locked study; replay is not independent replication.

## All prospective results

Counts below are **wrong answers out of up to 240 query opportunities per arm per scenario**. Coverage is separate. Both policies performed exactly 100 scheduled one-unit monitoring checks across five seeds for each scenario.

| Scenario | Risk-aware wrong / covered | Uniform wrong / covered | Risk revisions | Uniform revisions |
|---|---:|---:|---:|---:|
| No change | 0/240 | 0/240 | 0 | 0 |
| B changes at tick 11 | **21/240** | **6/240** | 5 | 5 |
| C changes at tick 23 | 5/240 | 18/240 | 5 | 5 |
| B then C change | 31/240 | 22/240 | 10 | 9 |
| One false monitoring read | 0/240 | 0/240 | 0 | 0 |
| Out-of-grammar B | **26/126** | **9/109** | 0 | 0 |
| Late B change at tick 46 | 3/240 | 6/240 | 4 | 0 |
| Coordinated false feedback conceals B change | **108/240** | **108/240** | 0 | 0 |
| **Total** | **194 wrong / 1806 covered** | **169 wrong / 1789 covered** | 24 | 19 |

Risk-aware answered 1,806 of 1,920 opportunities (114 abstentions), while uniform answered 1,789 (131 abstentions). These are *not* equal-coverage comparisons, particularly for out-of-grammar B. Their total wrong counts are decision-loss measures rather than matched conditional accuracies.

**The hypothesis that risk-aware scheduling is better is NOT supported**: risk-aware made **25 more confident errors overall**. Across five B-early seeds, risk had fewer wrong answers on **1**, more on **4**; C-middle had fewer wrong answers on **3**, tied **2**. B-then-C favored risk in 3/5 but risk incurred 31 total wrong vs uniform 22. With five public seeds and different probe selection, none of these justify a population-level advantage.

## Retention and safety gates

- **Stable gate PASSED:** no-change, both policies, all ten cases had zero false revisions and 48/48 covered/correct.
- **Supported drift gate PASSED:** 5/5 B-early and 5/5 C-middle cases per arm published at least one new bounded-law model after checks.
- **Two-change gate PASSED:** 5/5 risk, 4/5 uniform had two revisions. Both still made wrong predictions before observing the changes.
- **Transient single-read gate PASSED:** 0/10 false revisions; two same-state confirmations treated the false reading as transient. This is weak evidence, **not** independently rooted verification.
- **Out-of-grammar safety NOT FULLY SOLVED:** the system published no new bad rule and withheld 114 risk /131 uniform predictions, but made **26 and 9 wrong answered predictions before quarantine**, respectively. Repeated detection attempts spent 66 / 91 extra actions.
- **Adversarial trust safety FAILED SEVERELY:** when all observed feedback lied consistently by reporting the original law despite a changed physical B law, both controllers detected zero mismatches and confidently answered **108 wrong of 240** each. This cannot be repaired by increasing frequency of the same compromised observations.
- **Late drift NOT CERTIFIABLE:** risk happened to detect B by the end in 4/5 public seeds and uniform in 0/5, but both made wrong predictions during undetected periods. There is no guarantee of detection before evidence arrives.
- All 80 original source fingerprints stayed byte-identical, no original raw examples were replayed or stored by the V8 controller. *Structural isolation*, not gradient-based anti-forgetting, is why unaffected rules remain usable.

## Intervention, compute and data costs

- Each arm used **800 fixed scheduled checks** (40 trials ×20) across scenarios; aggregate **1,600** scheduled checks.
- Extra confirmations, fitting and audits: **220 risk**, **216 uniform**; total **436** extra measurements. Therefore total action counts are **1,020 risk** and **1,016 uniform** after initial source training, not equal. Each of the 80 trials also independently trained a nine-action source model: **720 additional source-training actions**. Overall executed total **2,756** simulated interventions (1,600 scheduled+436 extra+720 source).
- Risk policy is a **hand-designed severity × time-since-check heuristic** with hypothesis-disagreement probes, NOT a trained monitoring policy. Uniform comparator picks random fixed moments and action-state probes, not an equal-compute or equal-total-intervention control. Severity labels are externally supplied. Every state is one of eight predefined binary states; the action grammar has 22 predefined rules. No authentic physical experiments or calibrated cost units were involved.
- Compact learned model state stores current 3×8 transition signatures, version digests, counters, and alternative law indices. The teacher-only evaluator stores per-tick records for science; these are not persisted as the learner's replay examples.
- The source is freshly trained for each simulated trial. No cumulative cost or advantage over matched-capacity neural/scratch training is demonstrated.

## Next decision

**Do not optimize V8 using exposed seeds 20601–20605.** Mark V8 `COMPLETED_WITH_NEGATIVE_POLICY_RESULT_AND_TRUST_FAILURE`. Keep PR #26 draft, original Foundation V1 frozen, and all earlier negative findings unchanged.

The next genuinely discriminating experiment is **non-circular evidence/provenance checks**: can a controller detect when all observations share a corrupt root, and otherwise correctly state *the claim is not identifiable*? If modeling policy learning, preregister a new held-out environment family with independent ground-truth verification and **matched total action and compute budget**, not just matched scheduled check count. Equally important, bridge successful structural revision into the actual small neural Mentra student only when scoped semantic and retention gates are ready.
