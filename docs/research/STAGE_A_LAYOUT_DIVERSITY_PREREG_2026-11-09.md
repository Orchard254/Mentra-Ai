# Mentra Stage A-L: prospective layout-diversity CPU experiment
Date: 2026-11-09. **Pre-registered before any Stage A-L optimizer steps.**
Owner's explicit prior approval covers exploratory CPU-only Mentra learning experiments; the latest request was to continue. This new study is separately identified and does NOT modify or authorize frozen Foundation V1 or Stage B.

## Motivation and hypothesis
In Stage A V1, the three-seed source-trained shared student averaged 12.98% accuracy on novel layouts and 39.97% on familiar layouts. We will test whether repeatedly training on only four layouts causes over-specialization. These public development results were already inspected; this is a **prospective exploratory extension, not confirmatory inference**.

## Primary contrast
Two arms: `fixed4` (g0,g1,g2,g3 in every epoch) and `rotating16` (g0..g15, deterministic permutation independently per seed and demonstration count, four layouts per epoch, all sixteen exactly once within epochs 1–4 and twice within epochs 1–8). The mapping is **identical for all hidden laws** within a seed/epoch/demo-count and depends on no rule coefficients or target outputs. All source (u,v,c) laws, samples per law, source law order, input dimensions, model, optimizer, CPU threads, and seed-specific initialization are matched. Development-only h0/h1 are NEVER training layouts. Layout distributions vary intentionally; this is the sole experimental intervention.

- New fresh seeds: 5301,5302,5303; not selected using previous seed performance.
- 16,588 parameter SharedRelationalStudent, unchanged. CPU PyTorch 2.10.0+cpu, 2 threads, deterministic algorithms.
- AdamW, lr=0.001, weight_decay=0.0, betas=(0.9,0.999), eps=1e-8, cross entropy; no gradient clipping or scheduler.
- Eight epochs; 162 homogeneous batches x 64 = 10,368 presentations per epoch, 1,296 optimizer steps and 82,944 examples **per arm per seed**. Six runs: 7,776 planned steps / 497,664 planned examples.
- Evaluation at epochs 0,2,4,8 on the entire 1,536-case **development** grid of 16 heldout coefficient pairs: 768 familiar g0/g1 layouts; 768 novel h0/h1; separately 3- versus 6-demonstration strata. 36,864 planned development prediction presentations across six runs.
- The fixed4 arm must reproduce canonical V2 examples exactly. Both arms use the same 10,368 ordered source `TrainCaseKey` objects per epoch; no source/selection/reserved pair overlaps are allowed in the optimizer loop.
- On developer-heldout labels: the **20 public_reserved shapes are not cryptographically sealed** and will not be generated or scored. No privately sealed terminal exists.

## Interpretation registered before running
Primary metric: final epoch-8 **new-layout (h0/h1) top-1 accuracy** in rotating16 minus fixed4, paired by seed. Descriptive improvement signal requires all 3 seed differences positive and mean absolute gain >=0.05 (5 percentage points). Secondary harm guard: mean familiar-layout accuracy of rotating16 must not fall >0.05 below fixed4. Failing either means no convincing positive evidence for this intervention. No inferential significance claim for n=3, and no training hyperparameter tuning using results. Report exact counts, all seeds, all predeclared checkpoints, actual CPU times, and resource usage even if negative.

**Limits:** Source and control BOTH use actual meaningful relation targets (not corrupted labels); randomized negative control has been studied separately in Stage A V1. This study isolates data diversity; it does not yet answer whether a source-trained neural representation beats an unrelated-pretrained neural model. Above-chance heldout rule prediction does not imply zero-rehearsal continual learning. Any future Stage B training must be independently authorized.

## Source and integrity locks
New runner pretraining SHA-256: `efff47dc17c01744038b20a549b902844f48c637fe12a9630d943b747052c9f4`
New six-test preflight SHA-256: `1f853f512fe9e5e62d0ae5417844c27059c42edfa25de4c5bdd62602a66b784f`
Original shared model SHA-256: `1a067bf6884add43a7f190740d032d7fba211ac9a89024da1dc90354cc6baa04`
Existing V2 generator SHA-256: `e626681f1c840ed50cea6799c8c1af70686b91badc8eae6bb3cf302631bddfa8`
Original Stage A runner SHA-256: `e2e0ae61c4d0e89a7f9daee59fe73774999aa778e83fe84e3cd618772bbc8bb1`
Original frozen Foundation threshold git blob SHA: `9e29c876ec584a629da3aa2fc056b532be0d47bf`.
Local preflight: 65/65 mounted research tests passed, no optimizer steps (Python 3.13.5, torch 2.10.0+cpu). Original complete repo not cloned. The final Stage A-L run must not begin until protocol **and both source files** are committed and byte-verified on the research branch.

## Abort behavior
Any source-hash mismatch, loss non-finiteness, disallowed training law, incomplete paired batches, altered 16,588 parameter budget, partial seed run, data-dependent model selection, or runtime failure must be recorded as deviation; do not silently rerun/rewrite the study after inspecting results. No GitHub Actions runs because credits unavailable.
