# Mentra V32–V33: decision-Jacobian consolidation and feature-conditioning diagnostics

**2026-11-11. EXPLORATORY DEVELOPMENT. Not a breakthrough, not confirmatory fresh-seed evidence.** PR #26 stays draft/unmerged. This work extends (does not overwrite) V28–V31 adjudications, and does not use their protected evaluation seeds. V32 development seeds are 55001–55005, V33 extension-development seeds 55021–55025; 55101–55105 remain blocked and untouched.

## Why these experiments

V31 demonstrated a developmental positive transfer signal on globally unseen coordinates, but retained a stubborn acquisition weakness on XOR(source, bit5). An EWC-off ablation revealed catastrophic forgetting (62/400 or 81/400 net losses at downstream label budget 16 or 24) versus EWC-120 (2 or 15). V32 tested whether that failure arose from protecting *both classification logits*, including common-mode directions irrelevant to decisions. V33 tested whether native feature scale/redundancy rather than consolidation caused poor XOR acquisition and interference.

## Shared experimental protocol

- The actual source domain is 64 six-bit states, encoded as 7 tokens for native MentraLM. Pretrain the native 8,232-parameter Transformer on the **teacher-specified** rule OR(bit0,bit1) using **24 distinct source labels**, 80 optimizer steps ×32 current-source label presentations, then freeze it.
- The five *teacher-specified* downstream rules in order are XOR(source,bit2), AND(source,bit3), OR(source,bit4), XOR(source,bit5), NAND(source,bit2). Task identity, original raw six bits, and all 64 unlabeled feature coordinates are available to the learner. There is no autonomous rule discovery.
- For each seed, a globally reserved set of **16 states is excluded from all source training, downstream training, and validation**. A separate 48-state pool yields **16 or 24 current-task training states** and 8 validation states per task. The global heldout set is shared across five tasks. This is finite-domain generalization, not open-world composition.
- Each downstream task trains exactly 120 AdamW steps at LR 0.025 with batch 16, EWC strength 120, a 1,024-parameter trainable shared torso, and a frozen-on-completion 66-parameter readout per task. Five readouts =330 parameters. Consolidation stores 1,024 importance and 1,024 weighted-anchor floats. The native source is frozen after its own training and is excluded from the shared-adapter plasticity claim.
- After each task, compute importance using eight **current-task training states only**. No old-task labeled training rows enter a later optimizer gradient. Heldout labels are used for reporting after each stage, never to adapt optimizer steps or select checkpoints inside these reported runs. Old readouts are fingerprinted and held fixed after their tasks.
- The source cost per pretraining run is **80 optimizer steps and 2,560 label presentations**, plus feature extraction, and is counted when comparing source-pretrained to no-source controls. Each downstream arm pays **600 steps and 9,600 label presentations per 5-skill chain**. This cost is *constant* across new tasks, not progressively decreasing. Parameter, CPU process-time and resident memory diagnostics are recorded. Source training is shared between methods on the same seed.

## V32: decision-consolidation diagnostic (five seeds, 400 final heldout predictions per arm/budget)

The original logit EWC importance is the squared gradient of each output logit averaged across two classes and eight current-task training samples. Decision EWC instead computes the squared gradient of logit1 minus logit0; the method **matches the total importance trace** of original EWC on those same samples to avoid mistaking larger regularization for better alignment. Hard-decision EWC emphasizes the least-confident **current-task training** labels. The margin methods add a current-task correct-class margin hinge during the same 120 gradient steps.

| Arm | 16 labels: acquired / final / net loss | 24 labels: acquired / final / net loss |
|---|---:|---:|
| Logit EWC baseline | 320 / **319** / 1 | 374 / **372** / 2 |
| Decision-gradient EWC | 322 / **323** / −1 | 366 / **370** / −4 |
| Hard-example weighted decision EWC | 322 / **320** / 2 | 366 / **366** / 0 |
| Margin + logit EWC | 322 / **322** / 0 | 368 / **367** / 1 |
| Margin + decision EWC | 329 / **324** / 5 | 371 / **368** / 3 |

**V32 verdict:** No candidate dominates logit EWC on both budgets. Contrastive sensitivity improves 16-label final accuracy by four answers, but loses two answers at 24 labels; margin enhancement does not resolve the hard fourth task. A net negative loss means a later stage improved old heldout answers, not that all task skills were mastered. Every native source achieved **64/64** on the finite source truth; retained all readout fingerprints and updated the shared 1,024-parameter torso on skills 2–5. Some cells still lose two or three answers, so strict per-cell no-forgetting fails.

## V33: representation conditioning (five additional development seeds)

Without changing neural architecture or training budget, compare raw native features, untrained native features, raw-only control, concept-only control, native hidden channel per-dimension z-scoring, regularized whitening, PCA reconstruction using top eight components, scaling hidden channels by 0.3, or boosting the native source probability channel. **All channel statistics and PCA/whitening transforms were fit only on unlabeled nonheldout pool coordinates**, with no heldout labels and no global test coordinates used for fitting.

| Feature input | 16 labels: acquired / final / net loss | 24 labels: acquired / final / net loss |
|---|---:|---:|
| Pretrained native (unmodified) | 350 / **346** / 4 | 371 / **366** / 5 |
| Raw-only (native suppressed) | 309 / **308** / 1 | 321 / **322** / −1 |
| Random native (no source pretraining) | 305 / **304** / 1 | 338 / **332** / 6 |
| Hidden channels ×0.3 | 349 / **349** / 0 | 345 / **342** / 3 |
| Hidden PCA top 8 | 344 / **345** / −1 | 350 / **352** / −2 |
| Hidden z-score | 340 / **340** / 0 | 355 / **354** / 1 |
| Hidden regularized whitening | 336 / **334** / 2 | 348 / **344** / 4 |
| Source-probability boost | 345 / **341** / 4 | 368 / **359** / 9 |
| Source concept plus raw bits, hidden suppressed | 315 / **316** / −1 | 337 / **339** / −2 |

**V33 verdict:** With only 16 task labels, reducing hidden scale modestly improves final correctness (+3/400) and prevents the observed net forgetting, while top-8 PCA gives 345/400 and no individual heldout cell lost answers. However the same transforms **harm acquisition/final accuracy at 24 labels**: native unmodified yields 366/400, PCA only 352/400, scale×0.3 only 342/400. No predeclared one-size-fits-all solution for strict retention and full mastery emerges. The correct-source features substantially exceed raw-only and random-native on this development split, but this is a continuation of V30/V31's *exploratory* transfer signal, not independent sealed confirmation.

## Integrity, local verification, and constraints

- The tested local environment was Python 3.13.5, PyTorch 2.10.0+cpu with two CPU Torch threads. **16/16 newly added V32/V33 local regression tests passed**. Deliberate forgetting injection fails the retention gate while a clean control passes; another test instruments gradient-enabled target labels and finds only the current skill's labels; test partitions exclude global heldout coordinates from source training, target training, validation and conditioning-fit statistics.
- These 16 tests were run against *locally reconstructed* native model/bridge/routed V28 dependencies from the upstream repository, not a byte-identical full repository checkout. The new V32/V33 files were executed locally exactly as packaged, but **full repository CI and upstream integration testing were not run**. This limitation remains open; no remote CI success is asserted.
- V32 raw JSON SHA256: `ebd79e09e9cb9f04048a3b2062db70ebea46a83ccd10721c1c6264b9d81f00ac`; V33 raw JSON SHA256: `2a84602ebc39eaa410245ec433afe63ec601a551d15ecd97f681f49fe25d202c`. Full per-stage/per-seed raw evidence and test log are retained in the downloadable evidence package, not assumed committed to GitHub. GitHub carries source, tests, compact summaries and this report.
- These are small synthetic Boolean tasks with explicit bit identities and source operator. The original source Transformer does not update during downstream tasks, even though the reusable neural torso does. Fresh/protected seed independence, progressive marginal learning cost reduction, strict retention, and autonomous discovery gates **remain failed or unestablished**.

**Next research gate:** Diagnose XOR(source,bit5) target weakness directly through feature/activation and margin accounting; seek a fixed-capacity, reproducible mechanism that improves target acquisition while preserving all five prior learned decisions. Keep causally matched scratch/raw-only controls and total teaching cost in scope. Do not open protected 55101–55105 seeds until a prospectively locked intervention and exact native dependency verification exist.
