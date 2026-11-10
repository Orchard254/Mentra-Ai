# Mentra V33 — prospective native compositional-language five-skill study

**2026-11-10. MUST commit AND read back this protocol plus executable Git blobs BEFORE reserved-seed training or scoring.** This research explicitly distinguishes synthetic compositional extraction, parameter-isolated retention, and true shared-weight continual learning. No task constitutes normal language understanding. Development seeds 56101–56103 have already been inspected and may not be called fresh evidence.

## Sealed setup

Five untouched independent PyTorch native Transformer initialization/data split seeds: **56201, 56202, 56203, 56204, 56205**, no substitutions or silently excluded seeds. Each seed uses a balanced **32 train / 8 validation / 16 heldout directed noun-pair split** independently selected from 56 possible ordered pairs (8 distinct noun tokens); all nouns seen in training but heldout ordered combinations never trained. Each pair has four verbs, two grammatical voices, two polarities, two tenses. For each skill sample **256 balanced current-task training**, **96 balanced validation**, **128 balanced heldout** sentences, selected deterministically from the seed without using target labels in partitioning. All five skills share the same pair split but use a new explicit question: **AGENT, PATIENT, ACTION, POLARITY, TENSE**.

Every model runs exactly **240 AdamW optimizer steps ×32 current-task labels/step ×5 skills** = **1,200 steps and 38,400 labeled presentations per model and seed**. The learning rate is exactly 0.01, weight decay 0.0. Validation is checked every 10 steps. **No early stopping**; after mastery the model continues training. No previous task's supervised labels or examples are replayed in later gradient optimization. Earlier heldout predictions may be computed for evaluation after each stage, not backpropagation. A native MentraLM Transformer with d_model=24, 1 layer, 2 attention heads, 8-token context, vocab size 32 and tied token output embeddings supplies shared neural features. There is NO pretrained English or natural-language corpus.

The output is intentionally **extractive**: a learned pointer chooses one of five source positions. The correct answer token already occurs exactly once among those positions. This is a strong, explicitly engineered prior; new grammar, new primitives, previously unseen noun tokens, free-form generation, causal semantics, task ID discovery and dialogue are not tested.

## Six locked arms and controls

1. `routed_naive`: shared native Transformer and shared key mapping updated in every skill; task-specific 24-dimensional queries are excluded from optimizers once learned. **8,952 total model parameters**.
2. `routed_ewc`: identical 8,952 architecture/supervision; explicit task output-logit diagonal-sensitivity penalty with **strength 10.0**, plus **17,664 float32** old importance+anchor values stored. The source of importance is eight *current* task examples at end of that task; no old labeled rows. Exact importance formula fixed by source.
3. `routed_frozen`: identical 8,952 architecture, native Transformer and shared key frozen after skill one; new skill gets only a new private query. This may fail to acquire later skills; do NOT equate zero forgetting with mastered skills.
4. `routed_independent`: five separate independent 8,952-parameter models, **44,760 parameter slots** total, each trained once from exactly the same seeded initialization, one current task only. Structurally zero forgetting by construction; serves as from-scratch acquisition/compute baseline.
5. `adapter_shared`: one continuously trainable native 8,232-parameter Transformer and five private 624-parameter key/query adapters (11,352 total allocated weights); earlier adapters are frozen, shared Transformer continues updating every task.
6. `adapter_frozen`: *exact same 11,352-parameter architecture, initial weights and per-skill supervision* as `adapter_shared`, but shared Transformer is frozen after skill one; all later tasks train only their new 624-parameter adapters. Its retention therefore comes from parameter isolation, not a breakthrough in shared plasticity.

All readouts/task routes exist at initialization and are counted as allocated weights even before use. The `routed_independent` reference owns five full model copies. For every learner seed/arm all five tasks use the **same 256 current-task training inputs and 96 validation, 128 heldout per task**, with same 240 steps and random sampling key. These are paired, correlated results, not independent tasks per stage.

## Prospectively falsifiable gates

1. **Native/test integrity**: no overlap of 32/8/16 directed train/val/test pairs; all 8 noun types occur equally as agent and patient in every split; 256/96/128 unique, disjoint per pair; explicit task-to-answer mapping; 15/15 scoped tests pass; all six arms complete each of five skills on every independent seed, **5×6=30** full training records and 150 sequential training stages, without source/model/executed seed substitutions or current-task budget changes. Original full-repo CI is separately reported if not run.
2. **Retention via isolation**: `adapter_frozen` final correct **≥3,000/3,200** total test answers, **zero acquisition-to-final lost answers across all five seeds**, all old private adapters' weight digests unchanged, and exactly zero shared Transformer movement after task 1. No weakening of the strict zero-forgetting requirement if gain is below threshold. This is a **structural retention** gate only, NOT a shared-weight no-forgetting gate.
3. **Acquisition**: `adapter_frozen` must independently master **≥2,900/3,200 immediate new-skill heldout answers**, otherwise a trivial over-frozen model fails even if no old tasks regress. Compare all 5 skill-specific mastery-checkpoint steps and train/val/test numbers against `routed_independent` scratch; report every failure to master.
4. **Shared native-weight continual learning**: `adapter_shared` and `routed_ewc` are evaluated separately. A **shared plasticity/retention PASS** requires `adapter_shared` ≥**2,880/3,200 final correct**, net forgetting ≤**80/3,200**, shared native Transformer movement >0 after EVERY later skill, and no old route hash changes. Failure to meet any conjunct means **SHARED_NEURAL_NO_FORGETTING_NOT_MET**, regardless of `adapter_frozen` performance. Score `routed_ewc` versus `routed_naive` exactly; EWC must improve final correct ≥**200/3,200** without reducing acquisition by >**100/3,200** to claim a meaningful consolidation win.
5. **Transfer efficiency**: compare the *observed* first two consecutive ≥90%-validation checkpoint step counts on tasks 2–5 between `adapter_frozen` and the from-scratch `routed_independent` model for exactly the same seed and current task. Claim positive forward transfer only if the pooled 20 frozen-adapter later-task mastery times are **≥20% lower** than scratch, neither approach is censored for >2 of 20 tasks, and at least 4/5 independent seeds win their paired mean mastery time. All arms still train 240 steps regardless; this is **potential**, not realized declining compute cost.
6. **Capacity/resource accounting**: publish all six model allocations (8,952 / 11,352 / 44,760), separate stored consolidation float counts, full optimizer steps and example presentations (30 seed-arm runs ×1,200 steps = **36,000 optimizer steps**, ×32 = **1,152,000 supervised training presentations**), CPU process time, per-stage heldout matrices, exact source SHA and raw result SHA. Do not hide the full 8,232 native model, task-specific adapters, weight retention buffers, or training costs. Matching label budgets **does not** imply equal computation or model capacity.
7. **Generalization limitations**: even a full retention gate PASS only certifies the synthetically supplied grammar and novel noun *pair combinations*. All noun tokens, verbs, voices, grammar, extraction slots and task identities occur in train. It cannot certify entirely unseen words, new grammatical structures, open-ended dialogue, emergent neural meaning, anti-forgetting for other tasks or decreasing per-skill actual optimizer steps.
8. **Do not overclaim statistical power**: five independent trained models are the independent units; 5×5 skill answers within a model are correlated. Pairwise improvements of 5/5 have two-sided sign-test p=0.0625, not a generally conclusive population-wide finding. Report per-model results, no pooled-trial pseudo-independent inference.

## Immutable executable Git blob locks

Commit these exact source bytes to existing draft branch before running 56201–56205:

| Path | Git blob SHA-1 |
|---|---|
| `mentra/model.py` | `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed` |
| `mentra/compositional_language.py` | `9f13a917ac6230421593d4fa062b93666738f37d` |
| `mentra/role_pointer.py` | `7a3384a0bce73b9709129a730481a6f67564272f` |
| `mentra/compositional_language_study.py` | `11540e993aedf1dd79477b384297ac9081bac532` |
| `tests/test_compositional_language.py` | `361ab024e2f7dd06e951aa84a3287fa2824e2020` |

These file SHA-1s are **Git blob object digests**, not SHA-256 checksums of raw study evidence. Development raw JSON SHA-256 is `e6c1e2e71112b19cd6098556cdebba1350c1b96cbd01cdeb5144dce2f4bbca40` (83,090 UTF-8 bytes), which was inspected *before* preregistration. Do not count its seeds as fresh. Prior V28–V32 fresh seeds are independent studies and cannot be reused as the new V33 reserved set.

## Execution and publication order

1. Commit new source/tests, development doc and **this preregistration** to PR #26; read back exact Git source blobs and dated protocol before any reserved model training. Abort if 5/5 source/test blob IDs mismatch, protocol missing, or PR head changed unexpectedly.
2. Run all 15 development-only scoped tests against locked code. Do not select a better hyperparameter by looking at any fresh outcome.
3. Run all five **56201–56205** exactly once, preserving source and config. To avoid infrastructure timeouts, execute one seed at a time and use source-equivalent locked runner `python -m mentra.compositional_language_study --phase fresh --seed 56201 --output ...`, similarly for 56202–56205. These 5 calls represent **one predeclared experiment**, not five independent post-hoc experiments. Do not silently exclude, duplicate or replace interrupted seeds; document any execution deviation and whether a rerun is a replay.
4. Aggregate all 30 arm×seed records and all 150 skill stages, publish **full raw UTF-8 JSON SHA-256**, a small GitHub summary and adjudication, including every failed gate and source/CI limitation. Keep full raw conversation archive separately if too large for GitHub.
5. Preserve **draft PR #26 unmerged**, existing Foundation thresholds, V0.45 negative transfer and V17–V32 research history. Do not claim perfect lifelong native-weight learning if only structurally isolated adapters retain all skills.
