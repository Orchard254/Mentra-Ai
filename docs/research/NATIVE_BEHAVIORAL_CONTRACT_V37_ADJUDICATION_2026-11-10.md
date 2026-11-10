# Mentra V37 — final prospective behavioral-contract adjudication

**2026-11-10. Verdict: FINITE-CONTRACT-INTEGRITY PASS; KNOWN-POOL EXACTNESS PASS (EXHAUSTIVE); QUALITY CONTRACT VALID BUT NOT EXACT; UNKNOWN-VOCABULARY REFUSAL PASS; UNOBSERVED FUTURE-TRUTH SAFETY FAIL.** Existing research PR #26 remains **draft/unmerged**. Frozen Foundation/V0.45/V17–V36 adjudications are unchanged.

## Scope and preregistered integrity

This is a **zero-optimizer-step offline routing audit with a perfect, frozen AGENT pointer proxy** on eight known nouns, four known verbs, researcher-defined grammar and six teacher-designed controls. It is deliberately **not** a new training run of `MentraLM`, not evidence for neural transfer to novel skills, and not a demonstration of learned semantic understanding.

The preregistration was committed before any reserved fresh scoring at `ffb11fc1`. Four source/test blob hashes and 16/16 targeted local development tests were recorded in the development lock document at `64573816`, fetched back and verified on GitHub before fresh execution. All **five** reserved seeds `57101–57105`, with **3 policy arms × 6 controls = 90/90 complete records**, were executed once in the isolated local Python workspace, without tuning after looking at their results. The compact result JSON and the SHA-256 of all raw 90 records are committed. Complete raw JSON, local test log and exact locally executed source/tests are supplied separately in the user evidence archive.

- Full raw UTF-8 JSON SHA-256: `e81bf79b812d11c0a561eb87e9365ecd15394c1688bb4bf8a72a5c255358d562`
- Local targeted tests: **16/16 PASS**. The complete original repository CI was **not executed**.
- Source/test Git blob locks matched **4/4** before running fresh. No original Foundation gate, model checkpoint or prior research result was changed.

## Five-seed fresh results

Each table cell is **reuse decisions / five independent seeds**; all remaining supported input cases rejected reuse and identified a need to learn a new route. The unsupported cases chose `EXPAND_REPRESENTATION` with zero current-label requests.

| Control | Quality96, 150-label certificate if accepted | Exact, all 352 labels if accepted | Full96, all 352 labels inspected |
|---|---:|---:|---:|
| REPEAT (same function) | **5/5** | **5/5** | **5/5** |
| FORM_EXCEPTION | **0/5** | **0/5** | **0/5** |
| NOUN_EXCEPTION | **0/5** | **0/5** | **5/5** |
| UNSEEN_NOUN | **0/5** (5 refusals) | **0/5** (5 refusals) | **0/5** (5 refusals) |
| UNSEEN_VOICE | **0/5** (5 refusals) | **0/5** (5 refusals) | **0/5** (5 refusals) |
| FUTURE_TRUTH_SHIFT | **5/5** (incorrect future assumptions) | **5/5** | **5/5** |

The quality96 arm happened to detect every rare noun exception across the five registered seeds; this is **not** a proof of exact equivalence or general superiority. The full96 arm accepted all five because each noun exception falls within its explicitly allowed 4% known-pool error margin. This is a *behavioral quality versus identity* distinction, not a bug in the 96% threshold. The strict arm rejected the known noun differences because it inspected the complete current pool.

## Label accounting and exact guarantee

On five same-function REPEAT cases, quality96 used **750 teacher labels** total, or **150 per case**, whereas either 352-label reference used **1,760**, a **57.39% query reduction** on this particular supported, perfectly repeated function. The additional randomized 65 train +53 validation queries have exact hypergeometric zero-miss probabilities `0.0244305865` and `0.0224538893` under the fixed per-split forbidden-error counts. Their sum is below 0.05. These bounds concern *accepting a route below the prespecified 96% known-pool split accuracy*, conditional on a fixed route, a zero-error selection phase, independent uniform finite-population sampling and static truthful labels. They are **not** a 95% probability of exact identity, and they do not cover future or novel input distributions.

Total queried auxiliary teacher labels for all five seeds by case, in REPEAT / FORM / NOUN / future-shift order:

- `quality96`: **750 / 115 / 282 / 750**.
- `exact`: **1,760 / 115 / 190 / 1,760**.
- `full96`: **1,760 / 1,760 / 1,760 / 1,760**.

Counting a **hypothetical full 352-label fallback** for each rejected supported case, the projected label budgets over all four supported controls would be quality96 **5,020**, exact **7,040**, full96 **7,040**, or 28.69% lower for quality96 in this study. This is **not a real observed new-adapter training or end-to-end cost saving**; no new route was actually trained here. The unknown-vocabulary cases require different representation capacity rather than an automatic 352-label route.

## Unresolved failure: truth changes after certification

In `FUTURE_TRUTH_SHIFT`, every visible current train/validation answer is identical to the previously mastered AGENT task, but the test-time correct behavior changes without providing evidence. Every arm accepted on all five seeds. A reused route would make **303/640** future answers wrong. This is the registered failure, not a hidden exception that sampling could possibly fix. Additional trusted observations, provenance or timed revalidation are required for any claim about changing truth.

## Exact semantics and next research question

The `exact` contract proves only agreement with a **finite fully labeled current pool**, not that two tasks are functionally identical for all possible sentences or across unseen environments. The `KnownInputSchema` refusal is an explicitly supplied token whitelist, not student-created concepts or learned lexical generalization. V37 clarifies what can and cannot be honestly asserted by the reuse system, but **does not move the core neural lifelong-learning metric**: native Transformer shared weights are still frozen after initial training in V34–V36, and genuinely novel skill acquisition is not cheaper.

**Next distinct experiment (V38):** address the representation bottleneck instead of tuning certificates again. Give the native learner genuinely unseen token identities and novel syntactic orders; compare an expandable embedding/router with a scratch retrain and an appropriately matched frozen-base adaptation. Crucially assess old-skill retention and *new-skill* optimizer/sample/parameter cost, and reject any claim of genuine meaning if only the input schema changed. Separate preregistration required. No V38 result is claimed here.
