# Mentra V15 — Native shared neural continual learning: five-seed adjudication

**2026-11-09. Verdict:** `PARTIAL_SHARED_NEURAL_RETENTION_IMPROVEMENT_WITH_PERSISTENT_FORGETTING`. A small native-PyTorch neural experiment, **not** Foundation V1 certification, no-rehearsal five-skill mastery, new language understanding, or decreasing marginal training cost.

## Provenance and experimental ordering

V15 introduced a new experimental head and harness, without modifying `mentra/model.py` or any earlier research. The preregistered protocol `SHARED_NEURAL_RETENTION_V15_PREREG_2026-11-09.md` and the exact development-tested learner, study and tests were committed in draft PR #26 and their Git blob hashes verified **before** touching reserved fresh seeds **32601–32605**. Development seeds 32501–32503 and development-only regularization search (five values) are not counted as independent evidence. No model hyperparameters, task definitions, partitions or acceptance gates were changed after seeing fresh outcomes.

Original `MentraLM` architecture was executed on CPU using the repo's unchanged `mentra/model.py` (Git blob `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`), compact config 8,232 parameters. One frozen native source model per seed predicts OR(bit0,bit1). All five student skills use this frozen representation, raw input bits and task ID. Their labels are Boolean XOR/AND/OR task targets. No raw-text comprehension, open-world rules, genuine grounding, or parameter sharing in the source model was tested. Full native repository CI and GitHub Actions **were not run**; the local research checkout's `mentra/__init__.py` was empty rather than the original Torch-importing initializer.

The full isolated Python 3.13.5 / PyTorch 2.10.0+cpu **206/206 tests passed both before and after** fresh evaluation. All 5 native source heldout scores were **16/16** (=80/80 pooled). The native source parameter fingerprint and every independent frozen-head fingerprint remained unchanged. The current-skill-only training loop never replayed earlier task labels or input rows; consolidation computed 24 per-example output-sensitivity gradients at the *end of acquisition* of each current skill, before those current states were discarded.

## Complete final heldout results

Five exact seeds ×five skills ×16 heldout state predictions = **400 prediction opportunities per arm**. All arms predict on all 400; there is no abstention. Tasks are trained sequentially: XOR bit2, AND bit3, OR bit4, XOR bit5, AND bit2.

| Final after skill 5 | Naive shared | Consolidated shared | Frozen per-skill control |
|---|---:|---:|---:|
| XOR bit2 | 18/80 | **36/80** | 72/80 |
| AND bit3 | 42/80 | **55/80** | 76/80 |
| OR bit4 | 48/80 | **65/80** | 78/80 |
| XOR bit5 | 54/80 | **59/80** | 74/80 |
| AND bit2 (final new skill) | **76/80** | 68/80 | 76/80 |
| **Total** | **238/400 (59.5%)** | **283/400 (70.75%)** | **376/400 (94.0%)** |

Per seed, consolidated minus naive final correct across five skills was **+9, +12, +1, +8, +15**, respectively for seeds 32601–32605. **Five out of five** strict paired improvements meet the preregistered **relative forgetting reduction** gate (required >=4/5). Exact two-sided sign test for 5/5 concordant seeds is **p=0.0625**; do **not** call it a statistically established universal benefit.

## What was forgotten / not learned

At acquisition, first XOR skill scored 72/80 pooled across both shared arms. After all five tasks it fell to **18/80** under naive sequential learning, or **36/80** under consolidation. Consolidation thus reduced but did **not** eliminate catastrophic forgetting. Intermediate tasks also deteriorated. Consolidation's final fifth skill scored **68/80** versus naive **76/80**; the mechanism can trade new-task plasticity for old-task stability. The five separate frozen heads preserved their exact previous scores by construction, but use 5x the trainable target parameter storage and do not demonstrate shared plasticity.

**Strict lifelong-learning/no-forgetting gate: FAILED, 0/5 seeds.** The preregistered criterion required every skill >=15/16 after five tasks, at most 1/16 degradation from acquisition for every older skill, on >=4/5 seeds. Neither shared policy met this; the consolidated method often degraded far more. Even frozen heads were not guaranteed full mastery of every new skill (some acquired at 12/16–14/16). There is **no** valid claim of a five-skill retained-learning breakthrough.

## Cost and architecture accounting

- Native frozen source: **48 distinct labeled states**, 80 optimizer steps ×batch32 = **2,560 supervised label presentations per seed**; 8,232 native neural parameters. Source weights were shared across all three comparison arms in that seed and were trained only once in actual execution.
- Each target arm: five skills, 24 distinct task-labeled states each (may share *input configurations* across skills but labels/tasks differ), 120 optimizer steps ×batch16 = **1,920 presentations per skill**, **9,600 target presentations /600 optimizer steps per arm per seed**. Including source cost: 12,160 presentations and 680 optimizer steps for a single pretrained pipeline. All tasks had exactly the same fixed budget; learning-to-mastery cost was **not** measured.
- Actual experimental executions per seed: one source training plus **three** target arms (600 optimizer steps each), or **1,880 optimizer steps** and **31,360 supervised label presentations**. Across five seeds: **9,400 optimizer steps** and **156,800 label presentations**. The repeated sensitivity passes add **120 unlabeled backward evaluations per seed** in the consolidated arm, **600** across fresh seeds; no extra teacher labels.
- One shared neural target head contains **626 trainable parameters**. Consolidation additionally stores **626 sensitivity statistics +626 parameter anchors**, **1,252 extra scalar values** (not all weights trainable). The frozen per-skill control retains **3,130 target-head trainable parameters** (5×626) across five tasks. Native source 8,232 parameters in all arms. None demonstrates decreasing **marginal** labeled-example or optimizer-step cost; the training schedule is deliberately fixed.
- All inputs in this task are from a tiny finite 64-state Boolean world with 16 common held-out states per seed, not newly discovered semantic domains. Explicit task identity is supplied to the neural student. The study did not evaluate independently sealed hidden seeds, production latency, online user behavior or general language reasoning.

## Evidence and recovery

All five complete trial records (per-skill after-stage retention grids, source fingerprints, resource usage and model metadata) reside in deterministic JSON `SHARED_NEURAL_RETENTION_V15_FRESH_RESULTS_2026-11-09.json`, **76,080 UTF-8 bytes**, SHA-256 **`46c61890fa44a38894af45420f4de88bebb8904483a65a74113ae7aff7accae1`**. GitHub stores its exact zlib+base64 representation `SHARED_NEURAL_RETENTION_V15_FRESH_RESULTS_2026-11-09.json.zlib.b64`, not a casually substituted summary. Regenerate the raw output (a replay, not independent replication) by running the locked `--phase fresh` command from the protocol. Decode committed payload with:

```bash
base64 -d docs/research/SHARED_NEURAL_RETENTION_V15_FRESH_RESULTS_2026-11-09.json.zlib.b64 | python -c 'import sys,zlib; sys.stdout.buffer.write(zlib.decompress(sys.stdin.buffer.read()))' > /tmp/v15-results.json
sha256sum /tmp/v15-results.json
```

## Decision

**Accept V15 as a partial native neural integration milestone**, demonstrating that a compact diagonal parameter-importance penalty can reduce aggregate forgetting against one naive sequential control under matched target training. **Reject certification** of forgetting-free learning, consistently lower marginal cost, autonomous concept invention or general language understanding. Treat frozen per-skill heads as a valid safety/retention baseline but not evidence for shared neural parameter retention. PR #26 remains **draft and unmerged**; frozen Foundation findings, including negative V0.45 transfer, remain unchanged.

**Next decisive study**: isolate *retention versus acquisition* with a reserved validation split for per-skill time-to-mastery; compare balanced retention-performance and alternative fixed-parameter mechanisms (e.g. gradient projection using statistics rather than replay, dynamic sparsity) under cumulative CPU/memory budgets; use a predeclared harder family and causal or language-like observations. Do not tune on these five fresh seeds and call it a new replication.
