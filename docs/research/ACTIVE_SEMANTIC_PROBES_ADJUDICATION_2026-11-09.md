# Mentra Active Functional Semantic Repair V1 — adjudication

**Date:** 2026-11-09. **Judgment: SYNTHETIC_ACTIVE_QUESTION_FEASIBILITY_PASS**, not general semantic understanding. [Pre-registration](ACTIVE_SEMANTIC_PROBES_PREREG_2026-11-09.md) and source code/tests were committed to the concept research branch **before any fresh seed** 11701–11705. All five fresh runs are preserved in JSON. Source bytes were not changed for model selection. No neural weight updates and no Foundation V1 threshold changes.

## Why the experiment matters

Earlier Mentra fixed-functional semantic repair used **16** new trusted concept labels (two concepts × eight one-hot action effects) to align concepts after an action-ID permutation. This study asks if Mentra can use its own frozen knowledge to choose the **most informative observation**, request supervision when it matters, and stop when all interpretations that still fit the evidence agree on every possible configuration. It represents 40,320 candidate action mappings. Answer selection is a deterministic maximin split on the *model's* predictions, without reading teacher answers until a query is chosen. It can ask about sets of 1–3 actions, and its verification logic checks all 256 finite Boolean states, not the held-out test rows.

Each run learns the source parity concept with **80** source-room labels and a derived target parity concept with **64** target-room labels, then freezes both. A third room independently rewires 26 noisy sensor channels and fully permutes eight action IDs. Its reserved **48 possible probe states** are disjoint from the **64** final evaluation states and the **144** source/target training states. The new-room learner receives answers **only to the questions it chooses**. Two held-aside verification questions, one per frozen concept, are charged as extra labels. Their source is the same synthetic trusted teacher; they are not independent real-world corroboration.

## Five fresh seeds, exact outcomes

| Seed | Active selection + audit labels | Active physical action activations | Candidate action mappings remaining | Target /64 | Retained source /64 | Random 8 target coverage /64 |
|---|---:|---:|---:|---:|---:|---:|
| 11701 | 9 + 2 = **11** | **17** | 144 | 64 | 64 | 26 |
| 11702 | 8 + 2 = **10** | **16** | 144 | 64 | 64 | 32 |
| 11703 | 8 + 2 = **10** | **15** | 144 | 64 | 64 | 32 |
| 11704 | 9 + 2 = **11** | **16** | 144 | 64 | 64 | 28 |
| 11705 | 8 + 2 = **10** | **15** | 144 | 64 | 64 | 32 |
| **Total** | **52 labels** | **79 activations** | — | **320/320** | **320/320** | **150/320 covered** |

All five active arms achieved whole-256-state **portfolio-specific output agreement**, the two held-aside audit questions agreed, and earlier concept fingerprints stayed unchanged. **All 5/5** passed the predeclared ≥4/5 seed feasibility gate (≤12 paid labels, fewer than 16 paid labels, full source/target accuracy and coverage, correct audit).

## Meaningful controls and honest cost comparison

| New-room policy | Labels over five seeds | Physical action activations | Target correctly predicted / total test | Frozen-source correctly predicted / total test | Explicit whole-domain agreement |
|---|---:|---:|---:|---:|---:|
| **Active + 2 audits** | **52** | **79** | **320/320 (full coverage)** | **320/320 (full coverage)** | **5/5** |
| **Fixed prior 16 singleton probes** | 80 | 80 | 320/320 (full coverage) | 320/320 (full coverage) | Not separately measured by old API; model retained 144 mappings |
| Random 8 probes | 40 | 87 | 150/150 correct **conditional on 150/320 coverage** | 224/224 correct **conditional on 224/320 coverage** | 0/5 |
| Random 16 probes | 80 | 165 | 320/320 (full coverage) | 288/288 correct **conditional on 288/320 coverage** | 4/5 |

**Supervision benefit, not physical-action breakthrough:** Active used an average **10.4 paid concept labels** per new room, versus 16 for the fixed design (**35% fewer new-room labels**). But activating multiple interventions in some queries means the **physical** cost was **15.8** action activations per room, versus 16 for the fixed design. Counting old concept pretraining, cumulative supervised labels are **154.4 versus 160 per seed** (a **3.5%** reduction), NOT a 35% cumulative learning-cost reduction. All policies share 80+64 prior source/target labels and 768 unlabeled before/after calibration pairs per seed, plus raw noisy sensing. The active query engine uses NumPy and explicitly enumerates 8! mapping candidates; compute/latency and memory costs are NOT yet competitive with the old specialized 16-probe verifier.

**An especially important caution:** The random-16 control scored 64/64 on target on seed 11705, but could not certify whole-domain agreement and abstained on 32/64 source cases. An apparently perfect target-only test score can conceal unresolved semantic ambiguity. This is a **portfolio-specific functional** guarantee, not recovery of unique action identities (144 permutations remain) nor a guarantee the learned concepts are true in other worlds. Additionally random-8's non-abstained answers are all correct: do not report its uncovered examples as incorrect guesses.

## Prespecified difficult/negative tests

- The active controller refuses unrequested, stale or non-Boolean probe answers.
- If a separately chosen held-aside answer contradicts the model, it revokes the learned mapping and abstains.
- Under an underpowered probe pool for a conjunction of three difficult factors, the controller reports `UNIDENTIFIABLE_WITH_AVAILABLE_PROBES` and abstains on ambiguous states; it may still answer those states on which all surviving interpretations agree.
- It verifies that source fingerprints have not mutated and that no selected or potential teacher probe state overlaps the held-out test partition.

## Transparent post-run **physical-cost-only** amendment

The first fresh-result JSON accidentally counted action activations for *selected* questions but omitted action activations for the two held-aside audit questions. The student model, selected probes, predictions, teacher labels, pass/fail gates and candidate mappings were **unchanged**. An explicit post-run metadata-only correction added the physical cost of the audits (3–4 action activations per seed) and one regression invariant. Both the original and corrected results are retained:

- `ACTIVE_SEMANTIC_PROBES_ORIGINAL_FRESH_RESULTS_2026-11-09.json`: original fresh output, including undercounted activations.
- `ACTIVE_SEMANTIC_PROBES_COST_CORRECTED_RESULTS_2026-11-09.json`: replay after the accounting amendment, accurate total physical activations. Both source and target results, test coverage, selected probes, audit probes, and transcript digests were compared seed by seed and found **identical**. Elapsed times differ as expected.

This is a **post-hoc implementation correction**, not a new independent confirmation and not a different study. The pre-registered source SHA-256 in the original protocol remains the record of what ran in the first fresh evaluation; the later study/test-only source changes must be separately identified by their updated hashes.

## Reproducibility and limits

- Python **3.13.5**, NumPy **2.3.5**, CPU only. Nine new active-probe tests passed; **33/33** relevant scoped tests passed in separate modules (11 grounding, 6 drift, 7 passive-functional, 9 active). This is not a run of the full frozen Foundation repository test suite and no GitHub Actions were triggered.
- The results come from **public simulated seeds** and an engineered 8-feature, 8-action, 26-sensor, two-concept Boolean world with a trusted teacher. It has a fixed 48-query pool, fixed 8! hypothesis set, real computation cost, and a verified frozen concept portfolio. It does not discover unrestricted meaning or learn from arbitrary unlabelled experience.
- Next research hypothesis: **optimize information gain per *physical intervention* and per *teacher label***, while preserving underidentification and whole-domain agreement. The new system should also detect when its prior concept grammar is wrong, since no amount of action-ID remapping can repair an incorrect frozen concept.

**Verdict: active questioning reduces teacher supervision on this controlled semantic-repair task; physical work and total cumulative learning savings remain minimal.**
