# Mentra AI — Six-Stage Research Roadmap

| Stage | Focus | Status | Gate to progress |
| --- | --- | --- | --- |
| **1** | Working small student, controlled training and basic constant/repeat diagnostics | **DONE** | Verified executable training, narrow repeat T1/T2 success and archived baseline without claiming language mastery |
| **2** | Rule generalization and sample-efficient acquisition, including cycle3 long-length failure analysis | **IN PROGRESS (RUNS PAUSED)** | V0.41 finalized negative transfer; V0.42 scratch cycle3 preregistered, awaiting explicit training permission |
| **3** | Cumulative learning / forward transfer from independently qualified prior skills | **NOT STARTED** | Preregistered matched scratch/transfer/control comparisons with replicated faster learning, full cost and censor handling |
| **4** | Retention and genuine composition of learned rules | **NOT STARTED** | Per-rule old-skill retention plus unseen-combination and counterfactual composition at preregistered gates |
| **5** | Grounded language roles and relations (agent/patient/action, evidence and UNKNOWN) | **NOT STARTED** | Fresh lexical/syntactic/voice counterfactuals, answer+evidence agreement and earlier-skill retention |
| **6** | Bounded adaptive teacher, independent student release and robustness | **NOT STARTED** | Independently replicated gains vs fixed curriculum, no significant regressions, documented CPU costs and owner approval |

## Composite issues — fix before any future authorization
- **C1 (interleave successor/constant):** The historical constant is chosen from the successor ring, allowing an apparent simpler relationship. Move the constant symbol **outside the ring** (for example, separate symbol not in `abcde`) and freeze new alphabet, generator, period and leakage tests before any C1 run. This is a **design fix only**.
- **C2 (shifted cycle3):** Period is 15; two complete periods require **at least 30 prefix tokens**, hence total sequence length at least **31 including answer**. Historical training cap of **24 total tokens** cannot supply this. A future separately approved protocol must increase the train length budget or change the task without falsely claiming the original two-period rule was met.
- **Successor, composites and T3:** Explicitly deferred; no training or implementation authorized by this roadmap.

## Open scientific uncertainties
Random position offsets have not been ablated on cycle3. Repeat2 may be solvable using a two-back byte shortcut rather than a reusable relationship representation. The V0.41 cycle3 cap may be insufficient, but extra examples could also just overfit. V0.36 lineages are shared-source descendants. Repeat pretraining may produce negative transfer, but V0.41 **did not prove** negative transfer.

## Immediate next task
V0.42 **protocol only**: 10 scratch cycle3 seeds, 200,000-example cap, 250 grid, intermediate-length T2b (25–47), retain T1/T2 and exact memorizer gate. Wait for owner authorization before executing. Official V0.3 remains unchanged.
