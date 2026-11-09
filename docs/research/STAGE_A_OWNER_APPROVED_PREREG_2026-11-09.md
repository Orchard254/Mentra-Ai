# Owner-authorized Mentra Stage A exploratory neural study — preregistered 2026-11-09

**This protocol is committed before the first optimizer step.** The user explicitly approved continuing with the previously discussed CPU learning experiment in this conversation. Scope: **new V2 Stage A exploratory learning only**. It does not authorize changes to frozen Foundation V1, its baseline, checkpoints, a1/a2, or a later Stage B continual-learning run.

## Locked grid (do not select after results)
- Existing shared neural architecture unchanged: 16,588 parameters, CPU-only, PyTorch 2.10.0+cpu, 2 CPU threads, deterministic algorithms.
- Only canonical V2 source training laws: 108 (u,v) shapes x 12 offsets, 10,368 unique cases per epoch. No selection or public reserved laws may enter optimizer batches. g0–g3 layouts, 3/6 demonstrations; 162 homogeneous 64-row batches per epoch.
- Development only: 16 publicly known selection (u,v) shapes, all offsets, g0/g1 familiar and h0/h1 new layouts, 1,536 rows. Public reserved 20 pairs are *not secret* and **must not be scored**. No confirmatory terminal exists.
- Paired seeds **5201, 5202, 5203**. The two trained arms are **source labels** and **seed-specific, per-case fixed class-balanced shuffled query labels**; both have identical source features, initialization, case order, batch sizes, epochs and optimizer.
- **8 full epochs**, fixed, no early stopping or LR changes. Train using AdamW with learning rate **0.001**, weight decay **0**, betas **(0.9,0.999)**, eps **1e-8**, cross-entropy, no learning-rate scheduler or gradient clipping.
- Full 1,536-row development evaluations at epochs **0,2,4,8**; development cannot drive hyperparameter search. Primary descriptive comparison: final *new-layout* accuracy, source vs shuffled-target arm, paired by seed. Secondary: known layout, overall, 3/6 demonstrations, losses, and all checkpoints; report individual seeds and spread.
- Proposed cap per arm and seed: **82,944 example presentations / 1,296 optimizer steps**. For all 3x2: **497,664 exposures / 7,776 optimizer steps**. Development predictions total 36,864 across six 4-checkpoint runs, separate from optimizer cost.
- Epoch-0 random-untrained model is neural reference. Static non-neural controls remain: symbolic affine solver 100% on development; copy-last familiar 23.44% and new 7.81%; class constant 8.33%. The scrambled-target arm is a negative control **not** a learned unrelated-task representation comparator.
- If a run fails or cannot complete, report exact completed steps/epochs and do not claim success or silently retune. Stage A zero-shot rule generalization is **not** continual learning or old-skill retention.

## Exact source lock (SHA-256 of bytes before learning)
- New Stage A runner: `e2e0ae61c4d0e89a7f9daee59fe73774999aa778e83fe84e3cd618772bbc8bb1`
- New protocol unit tests: `af95068f1f6720885258430ec395069a816581d8dfff6547bd4b96a0ffdd17dc`
- V2 generator: `e626681f1c840ed50cea6799c8c1af70686b91badc8eae6bb3cf302631bddfa8`
- Shared learner: `1a067bf6884add43a7f190740d032d7fba211ac9a89024da1dc90354cc6baa04`
- Batch scheduler: `4292eaac68b74a5cb678c7ed92a37f28107f3cf4fe9575e952f6492430cfea32`
- Label corruption control: `a8b25314a0dcca7a4042c7857b501bb8f2f3a507d7584420fbd90419ecbc2657`

Pre-run local check: **59/59** mounted research tests pass. The workspace is not a complete original Git checkout. All owner approvals remain scoped to this experimental study. Frozen Foundation thresholds remain unchanged.
