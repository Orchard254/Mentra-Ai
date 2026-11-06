# Mentra AI — Six-Stage Research Roadmap

| Stage | Focus | Status | Gate to progress |
| --- | --- | --- | --- |
| **1** | Working small student, controlled training and basic constant/repeat diagnostics | **DONE** | Verified executable training, narrow repeat T1/T2 success and archived baseline without claiming language mastery |
| **2** | Rule generalization and sample-efficient acquisition, including cycle3 long-length failure analysis | **IN PROGRESS (RUNS PAUSED)** | V0.41 finalized negative transfer; V0.42 scratch cycle3 preregistered, awaiting explicit training permission |
| **3** | Cumulative learning / forward transfer from independently qualified prior skills | **NOT STARTED** | Preregistered matched scratch/transfer/control comparisons with replicated faster learning, full cost and censor handling |
| **4** | Retention and genuine composition of learned rules | **NOT STARTED** | Per-rule old-skill retention plus unseen-combination and counterfactual composition at preregistered gates |
| **5** | Grounded language roles and relations (agent/patient/action, evidence and UNKNOWN) | **NOT STARTED** | Fresh lexical/syntactic/voice counterfactuals, answer+evidence agreement and earlier-skill retention |
| **6** | Bounded adaptive teacher, independent student release and robustness | **NOT STARTED** | Independently replicated gains vs fixed curriculum, no significant regressions, documented CPU costs and owner approval |

## Stage 5 — Prior evidence from earlier text-role research

Stage 5 remains **NOT STARTED as a new, approved milestone**. These previous versioned experiments are priors, not completed stage-5 gates:

- **V0.7:** Novel sentence-format answers were **36/288**, compared with **5/288** for the V0.6 source, while format-selection validation was **2/192**. This is narrow improvement without robust structural generalization.
- **V0.18:** Familiar-format word recombination reached **7/8** complete sentences, but **0/8** and **0/16** when formats changed. Familiar tokens/combinations are insufficient evidence of syntax transfer.
- **V0.21:** At retention-safe checkpoints the reduced-rate student reached **8/8** in one unseen format but **0/8** in another; the prespecified both-format gate failed.
- **V0.25:** Both paired and shuffled voice/negation instruction scored **0/48** on unseen passive-negative polarity; semantic composition was not established.
- **V0.28b–V0.30:** Single-pattern active-agent validation repeatedly reached **24/24**, yet older action skills regressed beyond retention gates (V0.28b, V0.29); V0.30 identified rehearsal coverage failure (**12 of 840** examples previously sampled per role), but broadening replay did not rescue retention. No stage-qualified model emerged.

**Implication:** Test jointly grounded agent/patient/action evidence, fresh counterfactual voice/role swaps, unknown-answer abstention, unfamiliar lexical/structural combinations, and full older-skill retention; do not reuse already exposed validation/final tests for selection. These historical priors do not authorize text-role training while that track is paused.

## Composite issues — fix before any future authorization
- **C1 (interleave successor/constant):** The historical constant is chosen from the successor ring, allowing an apparent simpler relationship. Move the constant symbol **outside the ring** (for example, separate symbol not in `abcde`) and freeze new alphabet, generator, period and leakage tests before any C1 run. This is a **design fix only**.
- **C2 (shifted cycle3):** Period is 15; two complete periods require **at least 30 prefix tokens**, hence total sequence length at least **31 including answer**. Historical training cap of **24 total tokens** cannot supply this. A future separately approved protocol must increase the train length budget or change the task without falsely claiming the original two-period rule was met.
- **Successor, composites and T3:** Explicitly deferred; no training or implementation authorized by this roadmap.

## Open scientific uncertainties
Random position offsets have not been ablated on cycle3. Repeat2 may be solvable using a two-back byte shortcut rather than a reusable relationship representation. The V0.41 cycle3 cap may be insufficient, but extra examples could also just overfit. V0.36 lineages are shared-source descendants. Repeat pretraining may produce negative transfer, but V0.41 **did not prove** negative transfer.

## Immediate next task
V0.42 **protocol only**: 10 scratch cycle3 seeds, 200,000-example cap, 250 grid, intermediate-length T2b (25–47), retain T1/T2 and exact memorizer gate. Wait for owner authorization before executing. Official V0.3 remains unchanged.

## 2026-11-05 — V0.42 owner final: COMPLETED_WITH_DEVIATION

- V0.42 20 records verified, but **PROVISIONAL / NOT CERTIFIED** because the 4201 scientific equality control failed and a missing `set -o pipefail` masked the control assertion, releasing dependent runs against the owner STOP condition. Preserve all protocol amendments and exact frozen provisional labels `OFFSET_HELPS` and `CYCLE3_NOT_RELIABLY_LEARNED_UNDER_THIS_SETUP` without promotion.
- Stage 2 next task: **V0.43 read-only analysis** of the 20 existing records only. No new training or re-runs. Transfer research and next stages remain BLOCKED.
- Future study design notes only: all gated steps use `set -o pipefail`; separate control prerequisite job with `needs` and `if: success()`; preregister outcome-level control (first-pass index, durable flag, terminal T2 tolerance) because hosted CPU runners did not reproduce bit-identical numerical records. No future run is authorized by these notes.


## 2026-11-05 — V0.45 accepted; Stage 3 sequential single-rule transfer FAILED
- Older roadmap statuses / immediate tasks above are historical snapshots, superseded by this dated owner adjudication. **Stage 3 (sequential single-rule curriculum → forward transfer) FAILED UNDER V0.45 PROTOCOL.** A median 3,750; B repeat-pretrained 17,125; C constant-pretrained 13,375; 4.30× and 3.34× slower, 10/10 paired seeds slower for each (p=0.001953125). **NEGATIVE_TRANSFER_CONFIRMED** for B and C. Does not establish failure for every possible curriculum.
- V0.41 unchanged; V0.42 remains provisional NOT CERTIFIED. Official model V0.3 unchanged; no weights saved/promoted.
- **Only authorized next task:** V0.46 preregistration and zero-optimizer-step in-runner preflight for A scratch period3, M uncued mixed periods {2,4,5}, N equal-count random warm-start; seeds 4401–4410. No training; STOP for owner review. Other new training and successor/retention/T3 tasks blocked.

## 2026-11-06 — Foundation phase replaces V0.47 as next job
Prospective roadmap is docs/foundation_v1/ROADMAP.md, with 10 preregistered cue-supported rules and a fixed first-five-skill primary chain, two families. Gate 0 harness tests only; Gate 1 naive baseline needs explicit owner approval; replay, frozen-base add-ons and combinations each need independent decisions. The historical Stage 3 single-rule V0.45 failure remains unchanged. V0.46 final report is INCONCLUSIVE_PRETRAIN.
