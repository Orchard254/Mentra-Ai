# E130: feedback-updating the authentic E129 risk head (preregistered before training)

Status at authoring: **NO E130 training run has been executed**. Date: 2026-11-14.

## Purpose and parent
Three SHA-verified immutable E129 checkpoint heads (1301, 1302, 1303), restored from user-supplied `mentra_e129_calibrated_abstention.zip`. E128 and every earlier model remains unchanged. The **E129 neural EvidenceGate head itself** (1793 parameters) is copied and then updated, so E130 tests actual retention/plasticity on the *same* experimental neural weights. This lineage begins at E106 surrogate, not at official Academy F1. The existing E130 standalone pilot PR #128 is independent and not used.

## Hypothesis
Verified consequence/edge feedback applied after each prediction can improve utility (+1 true asserted direct-copy edge, -3 false asserted, +0.1 abstention) over the frozen E129 baseline on new synthetic source networks without collapsing true-edge recall. Tests compare neural feedback to updating a linear logistic comparator on EXACTLY the same audited feedback, unshuffled vs shuffled labels, and an exact Bonferroni randomization test.

## Inputs and partitions
- Synthetic worlds from `mentra_e128/e128_challenge_world.py` for feedback TRAIN / dev / main heldout TEST, with 7 modes: sparse_probes, mixed_lags, smooth_drift, long_common_shocks, two_hop, no_copy, broadcast_contamination. Each network has 5 reporters, 20 ordered possible edges, 240 events. The world was previously designed and used for E128 stress; **not externally independent**, not a new blinded generator.
- **TRAIN:** 30 networks per mode per seed (210/seed); **DEV:** 20/mode/seed (140/seed); **TEST:** 30/mode/seed (210/seed). Distinct RNG streams seed formula in code: 430000+seed*1000+mode_index*101+split_offset (TRAIN:11, DEV:37, TEST:89). Only TEST untouched before checkpoints and DEV thresholds fixed.
- **Cross-family retention test:** 20 networks per each of 8 `e129_sealed_world.py` modes (160/seed), new RNG seed 920000+seed*1000+mode_index*101. This generator was *previously* used by E129, not a new sealed examination. A regression score cannot establish official Academy retention.
- Feature extractor exactly E129 `extract`, which exposes previously verified report truths and randomized probes; it never reads hidden parents to infer features. Ground-truth direct-copy edges are revealed only on audited TRAIN pairs to provide feedback; DEV gold only for checkpoint/threshold selection; TEST gold only to score outcomes after freeze.

## Intervention and learning
- For each TRAIN network, predict 20 ordered links with the currently updated neural model before observing labels.
- Audit every current asserted copying link at its inherited E129 confidence threshold, PLUS each other pair independently at fixed probability 0.30 (seeded RNG). If there is no audit, perform no optimizer update. Record queried labels. This is a *simulated feedback oracle* giving truthful direct edges, not autonomous discovery or self-supervision.
- **Neural**: optimize only E129 copied 1793 parameters, 1 AdamW step per network with new optimizer state, learning rate 0.0003, fixed weighted binary cross entropy (positive weight 5, negatives loss weight increasing with current predicted probability) on audited samples, grad norm clipping 2.0. **Shuffled feedback control**: same audited positions, randomly permuted ground-truth labels before training; parent/head architecture and budget identical.
- **Linear**: initialize from E129's saved logistic coefficients, update on precisely the same audited input/true-label batches with AdamW lr 0.0003 and weighted BCE (same positive weight and error weighting).
- No modification of original E129 files or E128/earlier weights; copy first. Parent hash/fingerprint rechecked after training. All old E129 thresholds retained for a secondary fixed-threshold comparison.
- Select **updated** decision thresholds using DEV only: same zero-null false-claims + global non-edge <=0.15% constraint as E129, optimizing verified true-edge recall; evaluate both DEV-chosen and **unchanged inherited E129 threshold**. Apply identical DEV threshold selection to static neural and adapted logistic comparator for fairness. Retain the E129 strict hybrid AND exact p-value check as an optional baseline.

## Evaluation and criterion
Report TP/FP/FN/abstention, accuracy of complete 5-source graphs, misattribution on no-copy/broadcast worlds, and per-pair utility on all 20 links per network; split by mode and seed. Paired utility differences with network-level bootstrap (1000 resamples, conditional on these model seeds/simulator). Compare post-feedback neural vs frozen E129, online logistic, shuffled labels and exact randomization. If *any* comparator is better, clearly report. Do not tune protocol against TEST outcomes. No merge/promotion based on this run; authentic Academy checkpoints, external validation, E129 model weights on natural evidence and catastrophic forgetting remain separate questions.

## Validation / failure policy
Source and protocol committed before TRAIN. Report actual tests and hashes, maintain negative results, never autoaccept. Official repository CI may be blocked by exhausted GitHub Actions credits; local focused checks are not full CI. Any failed condition yields **research-only negative or inconclusive**, not a hidden retry. E130's trained checkpoint binaries stay in user-visible ZIP, not Git.