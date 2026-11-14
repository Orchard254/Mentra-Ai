# E131 protocol — retention-aware updates to authentic E129 research checkpoint (pre-training)

Status: PREREGISTERED before any E131 gradient updates. Date: 2026-11-14.
Parent: E130 authentic experiment PR #129 (stacked on E129 draft PR #127). E129 parent checkpoints are SHA-verified; official Academy F1 is NOT part of this surrogate E106 research lineage.

## Question
Can changing the SAME trained E129 EvidenceGate weights with restricted, independently verified feedback improve utility on shifted source-copy cases *without* deteriorating its earlier-family behavior, compared to ordinary full fine-tuning and a frozen original?

## Arms and fairness
- STATIC: immutable original E129 EvidenceGate, 3 existing seeds (1301, 1302, 1303).
- FULL: update all 1,793 E129 weights on audited feedback.
- REPLAY: update all same weights, replacing 20% of current audited pair observations per step with memorized E129-family examples. Same optimizer steps and **same total label-count per gradient step** as FULL (less current-data exposure by construction).
- FISHER: update all weights with EWC-style diagonal Fisher-weighted quadratic drift penalty anchored to the original E129 parameters; lambda=20 preselected. The diagonal Fisher is estimated only from newly generated earlier-family TRAIN memory; no evaluation labels.
- SELECTIVE: freeze early layers and update only the final linear layer.
- Optional external benchmark: E129 saved logistic comparator remains frozen; compare utility and false-link claims. For source-copy truth, verified oracle edge labels are provided **only after a decision**; this is supervised feedback, not autonomous causal discovery.

Fixed audits across arms: on each TRAIN network, audit every link asserted by FROZEN E129 at the original inherited threshold plus an independent 30% sample of remaining links. Every arm gets the same audited current examples, same per-network gradient steps and same decision penalty; no model-specific extra query budget.

## Splits / generators
The existing E128 challenge simulator is used for TRAIN, DEV, heldout shifted TEST across 7 conditions: sparse_probes, mixed_lags, smooth_drift, long_common_shocks, two_hop, no_copy, broadcast_contamination. Five sources, 20 directed candidate edges/network. Per model seed, per mode: 24 TRAIN, 12 DEV, 24 TEST networks. Distinct new split RNG streams with E131-specific offsets; E129 earlier-family regression uses the existing E129 sealed-world generator, 8 modes x 24 fresh networks/seed.
Replay/Fisher memory: 14 E129-family cases per each of eight modes per seed with entirely distinct TRAIN RNG. Neither DEV, TEST nor retention data enters Fisher/replay training. This is NOT a newly authored external benchmark, and old simulator families were seen in earlier studies; independence is by RNG only.

## Optimization and evaluation
Clone genuine E129 weights and verify original sha256/fingerprint unchanged before and after. All older models frozen. AdamW learning rate 0.0003, weight decay 0.0001, consequence-weighted BCE (+5 positive label weight, negative error cost increasing with current model's confidence), gradient clipping 2.0; one optimizer step per feedback network. Selective uses same settings for its few unfrozen weights. FISHER penalty = 20 * sum(mean Fisher_i * (theta_i - theta0_i)^2 per tensor); replay replaces a prespecified 20% of current batch examples by old examples and does not increase total batch size. Do not adapt hyperparameters after seeing results.

Each arm's decision threshold is selected on DEV only using E129 zero false-claim rule on no_copy/broadcast and <=0.15% global nonedge assertions, maximizing TP. Also score the original unchanged E129 thresholds. No TEST or RETENTION labels used to select thresholds or train. Score TP, FP, FN, abstentions, complete networks, no-copy accusation networks and utility: +1 true claimed link, -3 false claimed link, +0.1 abstain. Paired network-level bootstrap 1000 resamples for heldout utility against STATIC; conditional on the 3 saved lineages.

Acceptance requires heldout mean utility better than frozen E129 with CI lower bound >0, old-family retention utility at least frozen minus 0.001 and no increase in old-family false-link count, no-copy false accusation not above baseline, and beating the logistic baseline on heldout utility. Otherwise research result remains negative/inconclusive. No merger/promotion even if gates passed without external blind tests.

## Provenance and falsification limits
- E129 source archive was owner supplied and previously SHA-verified (581/581). E130 experiment remains separate and its failed outcome must not be hidden.
- New data are generated from PREVIOUSLY used synthetic environments. This is a controlled mechanistic test, not an independently blinded proof of continual learning or generalization.
- Previously accepted Academy F1 is not loaded or retested.
- Full GitHub CI is unavailable due reported exhausted Actions credits; local focused tests/sha evidence only.
- Preserve a negative outcome. Save all new E131 child weights and inherited archive in downloadable ZIP, not GitHub; GitHub PR is DRAFT stacked on E130.