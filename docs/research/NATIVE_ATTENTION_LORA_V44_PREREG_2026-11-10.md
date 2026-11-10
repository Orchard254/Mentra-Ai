# Mentra V44 — native QKV LoRA without token shortcut: pre-fresh protocol

Date: 2026-11-10. Research PR #26 only, draft/unmerged, base Foundation V1. Keep all V0.45–V43 final verdicts frozen.

## Why V44 exists

V43 found that a new trainable token-ID embedding shortcut, **not the original native Transformer path**, explained a purported transfer benefit. V44 removes all *new* trainable token embeddings, all direct token-ID shortcuts, and all preassigned factor positions. It tests whether a rank-4 low-rank QKV attention update of the original native `MentraLM` can learn intervention factors from **only action-ID-labelled triples**, while old source inference uses the unchanged native path. Compare rank-0 native head-only, genuinely untrained native scratch with the same rank-4 update, and wrong intervention IDs. The teacher still supplies intervention type; the finite eight-label affine law solver remains externally designed. No open-ended semantic learning is claimed.

## Corrective discrepancy discovered before prospective seeds

The inherited V40 `change(s, 1)` maps verb v to `(v + 1) mod 4`. Applying it twice maps to `v + 2`, not `v`. However `factor_loss` penalizes `f(before)` versus `f(after after)` as if every action were an involution. This is a **real inconsistent intervention assumption** in V40–V43 and early V44 exploratory runs. Prior experiments are not edited or discarded. **V44 alone** defines the verb intervention `v XOR 1`, which flips parity and restores the verb in exactly two applications; all 512 generated triples are asserted to restore their starting sentence. Voice, polarity and tense already toggle. This change is part of the fixed V44 data-generating protocol, not a newly claimed improvement in general understanding.

A focused test also found rank-0 and rank-4 heads had different random initializations due to rank-dependent RNG consumption. V44 initializes the factor head independently of LoRA matrices and tests **exact identical zero-update rank-0/rank-4 predictions**. These two repairs occurred **before** any reserved fresh evaluation. All 15 local focused tests passed after repair.

## Study design and locked budgets

Fixed dev seeds **63301, 63302, 63303** were run and inspected; reserved fresh seeds **63401–63405** have **not** been run at prereg. No substitutions, restarts after seeing outcomes, or tuning on fresh. One native 1-block/2-head/24-dim `MentraLM` initialized per seed, with AGENT pretrained from 256 unique train labels for **200 AdamW steps×32**, qualified only if 96-label source validation score >=92 and two consecutive >=95% validation checkpoints; original heldout 128 audit-only. Training actor-patient pairs disjoint across train 256 / val 96 / test 128 per seed.

Each factor arm receives the same **512 unique action-ID-labelled intervention triples** (four interventions applied across sampled train examples), **300 AdamW steps×64** on them, no current-task rule labels in factor gradients. QKV rank-4 update has 384 trainable values, plus 128 trainable output-head values; rank-0 head control has 128. Attention and native hidden layers are actually traversed. Frozen token and position embeddings, transformer MLP, layer norms and original QKV weights remain unchanged; LoRA delta is used only in factor-mode inference. A separate scratch model with no old pretraining learns factors using the same intervention stream, rank-4 adapter, and head. Original AGENT forward never sees LoRA and cannot forget by construction; this is structural retention, **not shared-model plasticity**.

For downstream readout, only **8 current-task labels per rule** are selected based on learned binary factor states, and a fixed 32-hypothesis affine GF(2) solver is used (no neural new-rule gradient training). The six rules, including XOR tasks, are externally specified in synthetic data; stage decisions must be from train labels, not test. Report both answered coverage and correct among answered. Intervention IDs and conditional law space are engineered; this is not a natural language or unseen-factor-state learner.

Arms (fixed): `pretrained_lora`, `pretrained_head_only` (rank-0), `scratch_lora`, `scrambled_lora` (mislabelled transition action IDs). Each uses its own initialized head but identical within-arm seed recipe; source pretrained weights only in non-scratch arms. Compare cumulative old-source cost + new intervention cost against scratch new-task-only cost separately.

## Prospectively fixed fresh adjudication

1. Integrity: exact tested Git blob locks (source, tests, original `model.py`, prereg), 15/15 targeted tests before/after, 5/5 reserved seeds, 20/20 arm records, unchanged protocol and no replacement.
2. Source qualification: ALL five old sources must pass validation-only gate to claim end-to-end reuse; report failures as failures, never hide them.
3. New factor and chain acquisition: at least **4/5 fresh pretrained LoRA arms** must master all six rules at >=95% per rule and complete factor recovery (up to global per-channel sign). Otherwise native-factor-transfer **FAIL**.
4. Transfer advantage: compare pretrained LoRA to scratch rank-4. If pretrained is not at least as reliable over independent fresh seeds, or if cumulative old+new compute/labels are worse, do not claim beneficial forward transfer. Actual early mastery is not measured in this fixed-batch experiment.
5. Retention: old native and task route digests byte-identical; old heldout scores unchanged, old train rows excluded from factor gradient loop. Retention claim is strictly by structural path isolation.
6. Negative controls: rank-0 and scrambled must not be described as gains if they abstain; report rates and factor recovery separately.
7. All supervised label counts, new LoRA values (512), original native base (8,232), source old 200×32=6,400 presentations and new factor 300×64=19,200 presentations per arm, teacher task labels, time and any failures are reported. Do not conflate unique labels with gradient presentations.
8. Any preexisting benchmark bug discovered subsequently must be transparently documented; never silently rescore earlier studies.

## Inspected development outcomes (NOT fresh confirmation)

All three old source models qualified at 96/96 validation and 128/128 heldout. With the corrected two-step interventions, **pretrained LoRA 0/3 complete chains, rank-0 pretrained 0/3, scratched native LoRA 2/3, scrambled IDs 0/3**. New-task correctly answered: pretrained LoRA 128/1920 *covered 128*, head-only 0/1920 *covered 0*, scratch LoRA 1,664/1920 *covered 1,664*, scrambled 0/1920 *covered 0*. Correct/coverage are distinct; most unsuccessful arms abstained instead of being wrong on all 1,920. The first exploratory seed before the involution repair is not prospective evidence.

This protocol deliberately tests a potentially **negative** idea borrowed from parameter-efficient fine-tuning research: low-rank QKV updates. It does not assert that published LLM LoRA improvements will transfer to Mentra's 8,232-parameter synthetic native model.
