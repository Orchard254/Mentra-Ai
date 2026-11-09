# Mentra V15 — Native shared neural continual-learning test (preregistration)

**2026-11-09.** Additive to draft PR #26. This document was written *after* the development seeds **32501–32503** and consolidation-strength sweep, but *before* reserved fresh seeds **32601–32605**. Frozen Foundation V1 decisions, thresholds, V14 and older research must remain unchanged. No merge.

## Primary question

Does rehearsal-free *online diagonal sensitivity consolidation* in **one continually updated shared neural head**, using an actual trained and frozen native `MentraLM` PyTorch feature extractor, reduce forgetting relative to a naive continually updated shared head across **five sequential skills** in **three Boolean families**? Compare to a fixed set of separately frozen per-skill heads for structural retention; count costs and increasing capacity honestly.

## Methods and assumptions

- Real `MentraLM` from the repository, unchanged, with V14's native config: vocab32/context8/layers1/heads2/d_model24, **8,232 backbone parameters**. Pretrain it on 48 state examples for **80 AdamW steps ×32 = 2,560 supervised label presentations** per seed; freeze it afterward. A source skill is OR(bit0,bit1). Last 16 of 64 input states, shuffled with each fixed seed, are disjoint from all source/target training and used for evaluation only.
- Five sequential target skills: `xor_bit2` (XOR), `and_bit3` (AND), `or_bit4` (OR), `xor_bit5` (XOR), `and_bit2` (AND). All reuse the same source OR predicate; queries are explicit five-way task identities. Every target uses exactly **24 unique training states** from the first 48 input states, distinct 16 input states held out. Different skills may reuse input configurations but never replay *older skill labels*. The small Boolean task grammar is engineered; no raw natural language or autonomous rule invention.
- One single **626-trainable-parameter head** receives frozen 24-D normalized native features, the native source prediction probability, six observable input bits, and a five-way task identity. All arms receive the identical frozen feature bank and task-labeled training inputs, same per-task optimizer seeds/initial head parameters, batch16, **120 AdamW steps ×16 =1,920 labeled presentations per skill**. Every task is fully trained for the fixed step cap; never select a checkpoint from test scores.
- `naive_shared`: update the same 626 trainable parameters through the five skills without rehearsal or protection.
- `consolidated_shared`: same 626 shared weights, plus a diagonal *output-sensitivity* penalty against the most recent anchor, with importance accumulated across learned skills. Importance computed using 24 per-example input passes *at completion of each current task*, before its training data becomes unavailable. Only two 626-scalar summaries (importance and parameter anchor) are persisted, not prior input rows/labels. After each skill, earlier examples and labels are unavailable to the next optimizer. **This is an engineered heuristic, not exact Fisher information or a formal no-forgetting guarantee.** Development-only strength sweep tested 0.005, 0.015, 0.03, 0.05, 0.1; final strength fixed at **0.05**, decay **1.0**, before fresh seeds. Do not reselect strength based on fresh scores.
- `frozen_per_skill`: same 626-parameter head architecture and initial weights per task, but each of the five neural heads is stored separately and never retrained. Head capacity is **3,130 trainable parameters** across five skills, not shared plasticity. It tests structural retention, **not the original zero-growth/shared-weight ambition**.
- Evaluation: every acquired skill is re-tested on all 16 heldout inputs after every later skill. Record accuracy **at acquisition**, **after skill 5**, paired differences per seed, degradation per previously learned skill, and a full retention grid. Source fingerprints and independent head hashes must remain unchanged. Test results never control learning.

## Prospective gates and negative findings

1. **Source acquisition**: at least 4/5 seeds have 16/16 source heldout. If not, no positive reuse claim.
2. **Rehearsal/integrity**: five skills from >=2 families on all 5 seeds, no prior-skill label replay, source/frozen-head snapshot hashes unchanged on every trial.
3. **Relative forgetting reduction**: consolidated shared achieves a **larger final sum of heldout correct answers across all five skills than naive shared** in >=4/5 paired seeds (strictly greater; ties not wins). Separately report any deterioration of the fifth skill and earlier skills. If gate fails, retain the failure.
4. **Full-retention aspirational gate**: all prior skill accuracies must stay >= their acquisition accuracy minus **1/16**, and every skill >=15/16 after five tasks, on **at least 4/5 seeds**, for the consolidated arm. This is expected to be difficult and MUST be reported even if it fails.
5. **No marginal-efficiency claim**: all methods use 120 optimizer steps and 1,920 presentations per target. We do **not** measure time-to-mastery or reduced marginal cost. Any apparent forward transfer must be evaluated in a separate preregistered experiment with fair end-to-end budgets and sealed test data.
6. **Resource report**: per-seed native source 2,560 label presentations/80 steps; targets 5×1,920=9,600 presentations/600 steps **per arm**. 12,160 total presentations/680 steps for each pretrained pipeline, plus 120 extra unlabeled output-sensitivity gradient evaluations only in consolidation. Native 8,232 parameters; head 626 vs 626+1,252 saved scalar statistics vs 5×626. Do not count a single source pretraining five times inside one seed, nor hide it when comparing with other architectures. No full repo CI, GPU or Foundation training.
7. **Negative controls**: actual shared-head forgetting, EWC overrestriction, unmastered tasks, equal/better naive results, unexpected scratch-like behavior, heldout chance-level performance and excessive stored summaries remain in the adjudication.

## Fixed code hashes and reproducibility

All three new files were tested on an isolated but faithful copy of the original native `mentra/model.py` (Git blob `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`):

| File | SHA-256 (locally tested UTF-8) |
|---|---|
| `mentra/shared_neural_retention.py` | `6e3865ae5a342d2343adbdebe9075a394a09ae074f108d02cec09b63cd6aa2cf` |
| `mentra/shared_neural_retention_study.py` | `f4c58d1eb5075e30feb84d7b66c8fd8245c56760d74be383c88af585f539fdbd` |
| `tests/test_shared_neural_retention.py` | `725123bb15514715267d43070087c30b50fc390bca419f7d828fee986f68a60c` |

**Pre-score isolated suite: 206/206 passed** (13 V15 plus 193 V5–V14), Python 3.13.5, `torch 2.10.0+cpu`, 2 threads. The local `mentra/__init__.py` is empty, whereas original repository imports PyTorch at package import; complete original repository CI is **not** certified.

**Fresh command, ONLY after the locked source files + this preregistration are committed and GitHub-verified:**

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.shared_neural_retention_study --phase fresh --output docs/research/SHARED_NEURAL_RETENTION_V15_FRESH_RESULTS_2026-11-09.json
```

After evaluating fresh seeds, no changes to model, student training, protocol gates, partitions, teacher labels or seeds. If an error is discovered, report deviation and do not silently overwrite original outcome.
