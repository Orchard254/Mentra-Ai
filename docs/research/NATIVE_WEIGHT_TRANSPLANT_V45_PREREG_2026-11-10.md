# Mentra V45 — native pretrained-weight transplant diagnostics (preregistered)

**Date:** 2026-11-10. Continue existing **draft, unmerged PR #26**, branch `research/concept-formation-v1-2026-11-09`, base `research/foundation-v1-2026-11-06`. V44 negative-transfer conclusions and all prior frozen thresholds remain unchanged. **No V45 fresh seed may run before this exact protocol and the two executable source/test files have been committed and their Git blobs verified against the locally tested bytes.**

## Hypothesis and purpose

V44 pretrained rank-4 QKV LoRA failed to acquire the factor representation on 0/5 fresh seeds, while a scratch model acquired more. V45 is an **ablation diagnostic**, not an improved learner: determine whether AGENT pretraining damages the ability to learn intervention factors through a single layer group (token+position embeddings, attention + first layernorm, MLP + second layernorm, or final layernorm), or whether the effect depends on learned interactions across groups.

V45 keeps V44's corrected involutive verb intervention `verb ^ 1`, old AGENT source training, true `MentraLM` Transformer, rank-4 QKV factor LoRA, four position-free factor channels, named action-ID supervision, 512 transition triples, and engineered affine GF(2) downstream teacher-law learner (8 labels per task). No token-identity skip, no direct true factor bits in training. Actor/patient pair partitions are disjoint across train (256), val (96), test (128) within each seed. Both normal and reverse group transplants reuse the exact same **source and initial native weights for their seed**, the same factor-head init, action-labelled training records and minibatch index stream.

## Frozen arms and workflow

For each seed create a fresh native base and route from fixed seed; deep-copy it and train source AGENT for **200 AdamW steps×32 source-labelled examples**, validation every 20 steps; qualification requires >=92/96 validation correct and at least one **two-consecutive-checkpoint >=95%** streak. Source heldout is audit-only and never selects runs. No source step extension, retry, seed replacement, or pretraining rescue. Compute group digests before/after source training, and ensure they are unchanged during all factor fitting.

All **10 arms** train a rank-4 LoRA and position-free factor head for **300 steps×64 action-labelled triplet presentations**, with 512 distinct triplets and the same optimizer LR 0.012. The four groups are `embeddings`, `attention`, `mlp`, and `final_norm` (each includes its associated layernorm as indicated in implementation):

1. `source` — completely AGENT-pretrained native weights.
2. `scratch` — completely original-initialized native weights, no AGENT pretraining.
3. `scratch_with_embeddings`, `scratch_with_attention`, `scratch_with_mlp`, `scratch_with_final_norm` — start with the identical untrained native base; copy **only** the named pretrained group in.
4. `source_reset_embeddings`, `source_reset_attention`, `source_reset_mlp`, `source_reset_final_norm` — start with the entire AGENT-pretrained native base; restore **only** the named group to its exact original-initialized values.

Every arm retains its own independent factor adapter, but the source and initial weights are immutable. Source training cost is common pretraining expenditure, and **must** be charged for source and all arms containing any pretrained weights. Scratch has no source cost; the source base itself is not deployed or trained with an additional skill. Every task-law fitting uses up to eight external teacher labels. Full chain success requires all six tasks cover all 128 heldout examples and score >=122/128 per seed; old AGENT correctness is separately measured on the preserved source, never called continual shared-model plasticity.

**Critical causal caveat:** a one-group transplant can create out-of-distribution mixtures and break co-adaptation even if the group is valuable in its original network. A loss after transplantation **does not by itself identify an intrinsically harmful layer**. A uniquely causal attribution would require converging evidence from multiple compatible interventions, not present here.

## Frozen fresh-seed plan and gates

**Development seeds (already inspected): 64501,64502,64503. Fresh seeds (never inspected before GitHub code+protocol lock): 64601,64602,64603,64604,64605.** No replacement; one full run per seed; 50 model/arm records. Precommit source, focused unit tests, this protocol, and development summary; fetch SHA-1 Git blobs back and compare with the tested local files before fresh.

1. **Integrity:** 11/11 focused tests and Python compile pass immediately before and after fresh. Source and tests byte-identical to published GitHub blobs, original `mentra/model.py` unchanged. Five fresh seeds, exactly 10 arms each, 300 factor steps each, 200 source steps each; all count/hashes and completeness independently checked. Whole-repo CI reported separately, never implied by focused tests.
2. **Source qualification:** 5/5 sources qualified for any fully certified transfer conclusion. If fewer pass, report all results as diagnostic and mark certified source-transfer **FAIL**. Validation only is permitted for the gate; heldout is never permitted to select, retry or extend.
3. **Native transfer acquisition:** `source` must complete all six skills in >=4/5 seeds to count as native-transfer **PASS**, and achieve >=95% pooled correct *with full coverage* on all five novel laws. Even if it passes, it is not a speed/label-efficiency claim unless scratch contrast also supports it.
4. **Transplant-localization evidence:** nominate a candidate group only if `scratch` completes >=4/5, `scratch_with_GROUP` <=1/5, **and** `source_reset_GROUP` completes >=4/5 while `source` <=1/5. This joint strong directional rule deliberately avoids interpreting isolated poor transplanted results as a discovery. If no group meets all criteria, report `NO_SINGLE_GROUP_CAUSAL_LOCALIZATION`, with per-group results preserved.
5. **Retained old knowledge:** original source digest and old route digest must be unchanged after all arms; new factor optimizers must see zero old AGENT labels and zero true factor bits; old-retention is **structural** because source is not modified. New factor routes are independent, and no old-data rehearsal is used.
6. **Costs:** source = 200×32=6,400 gradient presentations and 256 unique old teacher labels +96 old validation cases. Each factor arm =300×64=19,200 action-labelled presentations from 512 distinct triplets, plus at most 6×8=48 new task-law teacher labels; no marginal optimizer savings because all arms are trained for identical steps. Always compare conditional correct/covered/possible separately. Raw seeds, source stability, group hash differences, all per-skill scores and pooled resource accounting are mandatory.
7. **Scientific scope:** exact original native architecture (1 layer, 2 heads, d=24), engineered synthetic grammar and action IDs, hand-coded affine law learner and complete 4-bit combinatorial state structure. No natural language, unsupervised true semantics, sealed generalization, non-affine operator discovery, model-capacity equivalence, or real GPT mechanism claim.

## Development findings locked *before* fresh

11/11 targeted unit tests PASS on Python 3.13.5 / torch 2.10.0+cpu; all three source validation sets qualified at 96/96 with source-stable-checkpoint passes. Three development seeds: `source` complete chains **0/3** (187 correct /256 answered /1,920 possible new), `scratch` **1/3** (1,408/1,408/1,920). Scratch plus pretrained embeddings **0/3**, attention **0/3**, MLP **0/3**, final norm **1/3**. Four inverse `source_reset_*` arms all **0/3** complete. This means no single group restored a successful source. It is **not proof of causality**; the scratch learner also failed on two seeds. Under this evidence it would be premature to assign one isolated culprit or to claim a successful adaptation breakthrough.

Local complete development raw JSON SHA-256 (seeds in order):
- 64501: `50368c371bfcce74a5ff8207768e2fb058981545c3bafab8c28eedc5a83e73eb`
- 64502: `bc8fc1f97591b1307fb33829aed52fc937e83679b38d2c722e3f4d1b31b9022e`
- 64503: `02bcaf229d7c6bdaba61fe94d307900aef17e4124f219761f355610023150fc1`

### Exact local code blob lock for GitHub read-back

- `mentra/native_layer_transplant.py`: **`824d72a76642bf660509d1c350bd5c0f1534627f`**
- `tests/test_native_layer_transplant.py`: **`f623376fda586868ba1c91a790afd38f4cb993e5`**
- original `mentra/model.py`: **`ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`**
- reused `mentra/native_lora_factors.py`: **`c925c7f6c1eaaf6111822c2f9332a5f117693fab`**

**No fresh V45 training or conclusion is contained in this protocol.** Leave PR #26 draft/unmerged and all earlier research unchanged.
