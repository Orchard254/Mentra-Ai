# Mentra V47 — hash-verified authentic native dependency subset, development-only

**Date:** 2026-11-11. **Research branch / PR:** `research/concept-formation-v1-2026-11-09`, [PR #26](https://github.com/Orchard254/Mentra-Ai/pull/26), head `73b9e5f0bb5be441856f59b50913f2bb0073e924`. **DO NOT MERGE.** The original Mentra continual-learning breakthrough remains **NOT MET**.

## What is newly verified

The earlier V47 benchmark used a manually source-derived reconstruction. This run instead used a **Git-blob-verified dependency subset**: the authentic `mentra/model.py`, original native chain, factor/intervention/graph/LoRA/sidecar modules, V46 teacher/learner, exact committed V47 source, and strict gate/test code. Every one of 15 relevant Python files was verified byte-for-byte against its expected Git blob SHA-1. All needed Python modules are the original GitHub source; **this is not a full git checkout** and does not validate unrelated repository-wide dependencies, CI, or packaging.

The local environment was Python **3.13.5**, CPU PyTorch **2.10.0+cpu**, two Torch threads. The original historical V46 diagnostic report records Python **3.12.14** and CPU PyTorch **2.15.0+cpu**, under commit `a45f5d3763634bc736c8ff7528f381e0db3ce6d9`. We independently fetched that older commit and confirmed that the V46 teacher/learner module, model, LoRA and sidecar files have **identical Git blob hashes** to the current branch. The environment mismatch is a **hypothesis**, not an established cause, of the differing old benchmark result.

**All nine** authentic V47 native integration tests executed and passed (no skips). The complete locally assembled V47 unit suite passed **62/62, with zero skips**, including deliberately injected false-gate results. Protected V46 seeds 64801–64805 and all other reserved seeds were **not touched**.

## Exact-source full three-development-seed result

Three historical V46 **development** seeds, 64701–64703, were rerun using both V46's existing `study_seed()` and V47's `run_development_seed()`. Per-seed old AGENT source accuracy and all six downstream stage records were compared. All V46↔V47 baseline pairs were **exact matches on every seed**.

| Arm | Correct / answered / possible | Complete 6-task chains | Factor recovery up to sign |
|---|---:|---:|---|
| V46 source+feedback (authentic current runtime) | **264 / 384 / 1,920** | **0/3** | Not fully recovered |
| V47 **pretrained baseline** | 264 / 384 / 1,920 | 0/3 | Not fully recovered |
| V47 **repaired pretrained** | **1,920 / 1,920 / 1,920** | **3/3** | **All four: 128/128 each, 3/3 seeds** |
| V46 scratch+feedback | 1,920 / 1,920 / 1,920 | 3/3 | All four |
| V47 **scratch baseline** | 1,920 / 1,920 / 1,920 | 3/3 | All four |
| V47 **repaired scratch** | **1,920 / 1,920 / 1,920** | **3/3** | **All four: 128/128 each, 3/3 seeds** |

The V46 pretrained condition is **0/0** answered on seeds **64701** and **64702**, but **264 correct / 384 answered** on seed **64703**. Its **total remains zero complete chains**. The historical V46 report instead recorded **0 correct / 0 answered** across all seeds. Since old V46 and new V47 baseline behavior matches *within* this environment, the earlier mirror's 264/384 partial coverage is **not demonstrated to be a reconstruction bug**. The exact cause of cross-environment historical drift remains unknown.

## Strict gate outcome and scientific conclusion

The original, unchanged strict gate was allowed to run to completion in one invocation. It produced all three seed artifacts and `summary.json`, then **correctly failed**:

```
AssertionError: EXACT_V46_REPRODUCTION_MISMATCH_SEE_ARTIFACTS
```

Its status fields show: `matches_historical_v46=false`, but `v46_v47_baseline_equivalent=true`, `v47_pretrained_four_factors_all_seeds=true`, `v47_scratch_four_factors_all_seeds=true`, `v47_full_recovery=true`, `v47_scratch_recovery=true`, and `no_sealed_seeds_used=true`. **Do not change or bypass this historical failure gate.** We provide separate machine-readable per-seed evidence and a success report *only for the native V47 repair under this runtime*, never a blanket pass or a revision to the archived V46 outcome.

This is strong, matched development evidence that V47's action-localized, normalized graph-supervised reader repairs pretrained factor accessibility **on the exact original source modules at this CPU runtime**. It is not evidence that prior pretraining makes new learning cheaper. Pretrained V47 spends **200 source optimizer steps + 50 factor steps**, scratch V47 spends **50 factor steps**; both also pay the common **512 action-labeled transition records** and **512 verifier same/different bits**, plus graph construction, feature calibration, memory and inference. The old native Transformer parameters remain frozen. This is not shared-weight continual-learning retention or understanding of arbitrary new rules.

## Limitations and next decision

- Exact source subset, not a full Git checkout, pinned requirements environment, or passing original CI. GitHub Actions' latest native job still has the pre-step `BlobNotFound` blocker; no step-level CI proof.
- Existing research used the three development seeds repeatedly; results are not untouched-seed confirmation.
- Four factor identities, action labels, a synthetic sentence grammar, and an engineered affine GF(2) task solver are supplied. Action-specific token positions are inferred from input changes, not semantically discovered across templates.
- Perfect factor scores are **up to independent sign**, a post-hoc diagnostic; heldout labels are not authorized for choosing operational orientation.
- The verifier graph still has unresolved components and undetectable adversarial wrong bridge edges without cycles.
- A matched scratch repair learns the same tasks with much lower **cumulative** optimizer cost. No credible claim of pretraining-efficiency breakthrough is supported.

**Next hard gate:** reproduce the historical V46 development result under the original Python 3.12.14 / CPU PyTorch 2.15.0 runtime or isolate a documented numerical/optimizer cause. Do not open protected seeds or revise the old result to fit the newer environment. After runtime alignment, test positional generalization and prospective cost-matched transfer only with a locked protocol.

See `V47_HASH_VERIFIED_NATIVE_RESULTS_2026-11-11.json` for exact blob identities and per-seed audits; the evidence ZIP includes unmodified strict gate logs (including intended failure), all generated per-seed JSON, the native 9-test proof, the complete 62-test log, and a SHA-256 manifest.
