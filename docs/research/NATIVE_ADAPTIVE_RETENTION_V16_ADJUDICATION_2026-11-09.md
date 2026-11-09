# Mentra V16 — native neural adaptive acquisition and retention: fresh-seed adjudication

**2026-11-09. Verdict: `FIXED_CAPACITY_PARAMETER_RETENTION_PASS_WITH_INCOMPLETE_ACQUISITION_AND_NO_CONFIRMED_EFFICIENCY_BREAKTHROUGH`.** Consolidation passes a narrower relative-retention gate, but the full forgetting-free, robust source-transfer and decreasing-marginal-cost objectives **FAIL**. This is a small synthetic CPU experiment with the original native `MentraLM` backbone, not an integrated self-improving language model.

## Provenance and scientific sequencing

- The executable source `mentra/neural_adaptive_curriculum.py` (Git blob `a0fb582099bade9738d2238febcb40194650ec63`), runner `mentra/neural_adaptive_curriculum_study.py` (blob `cac5090934716faacced148514025ae80b59ed3a`) and 17-test `tests/test_neural_adaptive_curriculum.py` (blob `04b3917dd5d4d78f2ed8eb7000247b7ae96e2f5a`) were GitHub committed, fetched and verified **before** fresh scoring. Dated `NATIVE_ADAPTIVE_RETENTION_V16_PREREG_2026-11-09.md` committed next, also **before** fresh scoring.
- Development seeds **33501–33503** informed the fixed methods and the added untrained-backbone negative control. Fresh reserved public seeds **33601–33605** were then evaluated with identical model source, seed lists, caps and hyperparameters. **5/5** records retained, five arms × five tasks per seed. **223/223** isolated Python 3.13.5 / PyTorch 2.10.0+cpu scoped tests passed before and **after** evaluation. Full original repository CI / GitHub Actions was not run; no old Foundation threshold or model checkpoint was changed.
- Source is the actual unchanged PyTorch `MentraLM` on 48 six-bit states, trained 80 steps then frozen. All five sources achieved **16/16 heldout (80/80)**. Source, untrained comparator and target test partitions were integrity-checked; no older task label entered a later optimizer loop. The test module's integration test uses **development only**, not fresh seeds.

## All fresh outcomes — final 16 heldout inputs × five skills × five seeds =400 per arm

| Arm | Final correct | Accuracy | Target updates | Target labels presented | Train+validation mastery events (25 possible) |
|---|---:|---:|---:|---:|---:|
| Fixed capacity, trained backbone | **327/400** | 81.75% | 2,830 | 45,280 | 14/25 |
| Fixed capacity, random backbone | **317/400** | 79.25% | 3,380 | 54,080 | 8/25 |
| Shared head + diagonal consolidation | **257/400** | 64.25% | 2,720 | 43,520 | 15/25 |
| Naive shared head | **248/400** | 62.00% | 2,710 | 43,360 | 16/25 |
| Shared head + dynamic gradient mask | **244/400** | 61.00% | 2,940 | 47,040 | 14/25 |

The two shared mechanisms share the exact same trainable 626-parameter layout. Consolidation and gradient masking each additionally retain **1,252** protection-statistic entries and execute **500 extra per-example sensitivity probes** across five seeds; those probes are not free. Fixed partition also has 626 neural-head parameters, but permanently divides the 16 hidden units into task-specific groups, so later training cannot update another skill's allocated parameters. It is designed structural isolation, **not** learned parameter-sharing protection. The five task identities and all Boolean formula families were supplied by the researcher.

### Paired final totals by seed (each total /80)

| Seed | Naive | Consolidated | Gradient mask | Fixed pretrained | Fixed random |
|---|---:|---:|---:|---:|---:|
| 33601 | 46 | 52 | 46 | 64 | 70 |
| 33602 | 46 | 52 | 51 | 66 | 57 |
| 33603 | 50 | 54 | 47 | 67 | 65 |
| 33604 | 45 | 49 | 54 | 65 | 54 |
| 33605 | 61 | 50 | 46 | 65 | 71 |

**Explicit preregistered gate adjudication:**

1. **Source/integrity PASS:** 80/80 source heldout; all 5×5 tasks attempted across XOR, AND, OR; no replay of earlier labeled task rows; source snapshots unchanged.
2. **Relative consolidation PASS (limited):** consolidated beats naive on 4/5 seeds but loses on seed 33605. Gain just **+9/400** overall; two-sided exact sign test with 4 wins and 1 loss **p=0.375**. This does **not** establish statistically persuasive general improvement or elimination of forgetting.
3. **Fixed-capacity isolation PASS:** at-acquisition and later heldout answers remain **exactly unchanged** for earlier task groups, in 5/5 seeds. **Strong quality gate FAIL 0/5**: no seed has all five final skills at ≥15/16. Isolation protects what was acquired; it does not guarantee adequate acquisition.
4. **Pretrained neural source transfer gate FAIL:** fixed pretrained beats random-backbone final accuracy in only **3/5 seeds**, though it uses fewer *target* optimizer steps in **4/5 seeds**. Accuracy and step savings are two separate criteria; the joint criterion is not met.
5. **Falling marginal-cost gate FAIL:** the fifth skill costs fewer optimizer steps than the first in **2/5**, rather than the required 4/5. Strict stage-by-stage decrease across all five skills occurs in **0/5**. In every seed the fourth XOR task reached the **160-step cap without validation mastery** for the fixed pretrained head, an unambiguous acquisition bottleneck. Tasks have different intrinsic difficulty, so even a nominal downtrend would not prove general diminishing marginal cost.
6. **Shared forgetting-free aspiration FAIL both:** even consolidated acquisition-to-final changes are severe. For the five tasks, consolidated heldout acquisition scores total **[69,75,73,59,64] /80** and final scores **[30,50,64,49,64] /80**; naive acquisition **[69,75,70,67,63]**, final **[30,51,56,48,63]**. Earlier skills can lose most of their performance.
7. **Gradient masking cannot claim superiority:** it is worse than both naive and consolidation in aggregate despite its additional metadata and probes. It is importance-based parameter masking, not orthogonal gradient projection.

## Source pretraining is NOT free

Five independent pretrained pipelines pay **400 native-backbone optimizer steps**, **12,800 source teacher-label presentations**, and **400 × 8,232=3,292,800 source parameter-update exposures**, in addition to their target-head updates. Thus fixed pretrained uses **58,080 total label presentations** (12,800 source+45,280 target), compared with **54,080** for the random-backbone fixed head (no source pretraining): pretrained uses **4,000 MORE** presentations despite saving 550 target updates. Its source+target parameter-update exposures are approximately **5,064,380** versus **2,115,880** for random: about **2.39×**. Source pretraining may have future amortized value across many skills, but this experiment does not establish that break-even point. Common maximum budgets are not equal actual compute, memory or supervision expenditure.

Measured target training wall time, summed across the five seeds in this isolated CPU runtime: naive **1.294s**, consolidated **1.803s**, gradient mask **1.531s**, fixed pretrained **1.375s**, fixed random **1.667s**; exclude native pretraining and post-acquisition probes, so these are **not** whole-pipeline runtimes or stable benchmarks.

## Scientific scope and integrity

The entire observable world has just **64** six-bit states; tasks are Boolean formulas with *known* task IDs and manual feature representation. Per-skill validation uses only **four** input states and repeated checks, so reaching train+validation mastery does not certify independent test mastery. The feature bank embeds every unlabeled configuration and the original native Transformer remains **frozen** between task acquisitions. Hence V16 has not demonstrated learning new shared *backbone* neural representations indefinitely, real semantic concepts, autonomous operator discovery, action truth, or language understanding.

Full exact fresh result JSON: `NATIVE_ADAPTIVE_RETENTION_V16_FRESH_RESULTS_2026-11-09.json`, **518,696 UTF-8 bytes**, SHA-256 `887b533419172f7d53b6499c8a68b9f2a11316faf852b6069a2f4dae377ffd3b`, supplied as conversation evidence artifact. It contains all five seeds, 25 task-training traces per arm, every train/validation checkpoint and retrospective heldout grids. **It is not stored in GitHub in full.** GitHub includes a distinct, explicitly labeled compact derivative `NATIVE_ADAPTIVE_RETENTION_V16_FRESH_SUMMARY_2026-11-09.json` with all five-seed final scores, cost totals and gate verdicts. Replaying public fixed seeds would not be an independent replication.

## Decision

Retain V16 as **positive evidence for engineered, fixed-capacity task-specific isolation** and a weak consolidation signal, alongside **negative evidence** for robust source-transfer accuracy and decreasing marginal learning cost. It does **not** certify the Foundation V1 breakthrough criteria. The next scientific gate should compare tasks matched for difficulty and test **new unseen sixth and seventh skills**, including what happens when the 16-neuron capacity is exhausted: new skills may require reuse, consolidation, capacity expansion or selective eviction. Study an explicit representation-learning mechanism instead of indefinitely optimizing heads on a frozen source encoder. PR #26 remains **draft and unmerged**; frozen Foundation, V14 and V15 verdicts unchanged.
