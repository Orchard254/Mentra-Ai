# Mentra E130 — Authentic E129 Feedback-Update Experiment

**Date:** 2026-11-14  
**Disposition:** **NEGATIVE for the primary continual-improvement hypothesis; research only. Do not merge/promote.**  
**Base:** verified E129 PR #127 research lineage (not official Academy F1).  
**E130 parent source:** user-supplied `mentra_e129_calibrated_abstention.zip`, with **581/581 SHA-256 manifest checks passed**.  
**Protocol preregistration:** committed *before* training as `experiments/e130/PROTOCOL.md` on `experiment/e130-authentic-feedback-e129`, commit `140282c96fe71d799e4b16e9f11db925975adea2`.

## Main finding

The E129 **existing learned neural EvidenceGate weights** were loaded and *copied* from the three original checkpoint files (seeds 1301, 1302, 1303), then fine-tuned on feedback after predictions. All older E128/other research weights, all archived E129 parent checkpoint files, and the original E129 models were held read-only. The child model's 1,793 parameters actually changed.

The updated models **did not achieve a reliable held-out improvement** over the frozen originals. On a new-RNG stress evaluation from the previously authored E128 challenge-world family (630 networks, 12,600 ordered candidate edges, 1,034 real directed-copy edges):

| Method | True copied links detected | False copy claims | Whole graphs exact | Utility* |
|---|---:|---:|---:|---:|
| Frozen E129, development-calibrated threshold | **828** | 19 | **448** | **0.1544683** |
| Actual E129 head updated by verified feedback | 815 | 19 | 442 | 0.1535397 |
| Original E129 logistic comparator | 782 | 16 | 425 | 0.1519206 |
| Online feedback-updated logistic comparator | 779 | **16** | 423 | 0.1517063 |
| Neural head updated on SHUFFLED feedback | 574 | 21 | 337 | 0.1358333 |
| Exact Bonferroni canary statistical rule | 670 | 29 | 344 | 0.1407222 |
| Updated neural AND exact evidence rule | 640 | **11** | 339 | 0.1430079 |

*Utility is average per candidate edge, +1 for correctly asserted copying, -3 for incorrectly asserted copying, +0.1 for abstention. It is not raw classification accuracy. The comparator conditions see the same case sets.

Neural minus frozen E129, paired network-level bootstrap, 1,000 resamples: **-0.0009286**, conditional 95% interval **[-0.0023889, +0.0003492]** — **includes zero**. Neural minus updated logistic: +0.0018333, interval [-0.0006111,+0.0039764] — also includes zero. Neural minus shuffled feedback: +0.0177063, interval [+0.0140556,+0.0211831]. All intervals are conditional on the three saved seeds, local author-defined simulator and DEV-chosen thresholds; they are not independent external significance tests.

### Original E129 family regression (480 networks / 9,600 candidate edges)

To look for interference with previously learned behavior, E130 also examined new RNG cases from the E129 sealed-world *simulator family*, already known from E129 (this is **not** its previously frozen exam and not a new blind test). Results:

| Method | True links detected (of 657) | False links | Utility | Exact graphs |
|---|---:|---:|---:|---:|
| Frozen E129, recalibrated on DEV | **542** | **41** | **0.1375729** | **364** |
| Feedback-updated E129 | 542 | 57 | 0.1324063 | 357 |
| Updated logistic | 572 | 51 | 0.1371563 | 375 |
| Updated E129 with its **old unchanged threshold** | 392 | 19 | 0.1306146 | 302 |
| Frozen E129 with its **old unchanged threshold** | 510 | 39 | 0.1352187 | 349 |
| Frozen E129 plus exact evidence gate | 308 | 5 | 0.1272604 | 275 |
| Updated E129 plus exact evidence gate | 305 | 6 | 0.1266562 | 272 |

The post-update neural model retained **542 true detections** under newly calibrated DEV threshold but made **16 extra wrong assertions** in the familiar family. Its utility declined by ~0.00517. With the *inherited frozen threshold*, its true-positive recall fell markedly (510 → 392). This is **interference/calibration drift** worth investigating; it does not by itself prove the specific biological or architectural mechanism of catastrophic forgetting, because E129 was never an accepted Academy stage and both model/threshold differ in some comparisons.

### Per-seed variability on held-out challenge

- Seed 1301: static 289 TP / 8 FP → updated 297 TP / 7 FP (improved).
- Seed 1302: static 290 / 6 → updated 298 / 8 (more recall, more errors).
- Seed 1303: static 249 / 5 → updated 220 / 4 (substantial recall decline).

Aggregate hides a strong seed dependence. This is **not** a stable gain across independent initializations.

## Training setup and what changed

- 3 exact saved E129 neural calibrators (1,793 trainable params each); same E128 frozen model loaded and verified. Actual parent hashes/fingerprints recorded in `results/seed_*_results.json` and the binary child checkpoint.
- 7 E128 challenge-world modes; **30 TRAIN + 20 DEV + 30 HELDOUT networks/mode/seed**. Separate 8-mode E129-family regression, **20 fresh networks/mode/seed**.
- For each training network, score 20 potential directional links, then reveal only audited direct-edge labels: current model asserted edges (using original E129 threshold) plus 30% sampled unasserted candidates. Across 3 seeds **4,358 audited link labels**, **920 positive** and **3,438 negative**; **629 optimizer steps** (209/210/210) in each new head. Audits are from a perfectly truthful *simulated oracle*. The model is not inferring truth without feedback.
- One AdamW step / feedback network, LR 0.0003, positive weight 5, extra consequence penalty on high-confidence wrong negatives, gradient clipping 2.0. Same audit positions and budget for updated neural, shuffled-label neural and initialized E129 logistic control.
- Thresholds chosen **only from independent DEV cases**, under zero DEV null/broadcast false claims and <=0.15% overall negative-pair assertion; retained original E129 thresholds scored separately. Nothing tuned on this run's test set after seeing its results.
- E130 source / protocol / local tests in `e130/`; saved child state dictionaries in `e130/results/` and inherited SHA-verified source/checkpoints in `work/`. No parent checkpoint was overwritten.

## Limitations, negative controls and merger decision

1. Synthetic observation, source-correlation and canary tasks; no externally authored data, real evidence, causal discovery or natural-language comprehension.
2. The E128 challenge generator existed and was used before E130; this is *fresh RNG*, not an independently designed sealed simulator. The E129-family retention test is a within-family regression, not a sealed Academy retention confirmation.
3. Feedback labels are **direct ground truth edges supplied by an oracle after each prediction**; the learner is not independently deriving correct answers from reward alone. This is partial supervised feedback.
4. Neural updated from the genuine E129 checkpoint, but prior E128/E119–E127 ancestor weights remained **frozen**. Demonstrates same-head parameter plasticity, not full system learning or true resolution of catastrophic forgetting.
5. Control logistic and frozen E129 remain competitive; the primary hypothesis of improvement is not supported on main heldout utility. The shuffled-feedback control doing worse supports that genuine labels affect the learning, **not** that they improve generalization.
6. Results were generated and tests run locally in Python 3.13 / PyTorch 2.10 CPU; **GitHub Actions and full repository CI not executed/verified**. Only focused offline test coverage is claimed.
7. PR is stacked on unmerged E129 and research-only; full binaries are not committed to GitHub. The official Academy F1 checkpoint is still a separate lineage and this E130 is **not qualified**.

**Final decision:** **Research negative / not accepted / do not merge**. The observed old-family regression suggests a meaningful follow-up on retention-aware regularization, selective plasticity and replay using *the same authentic E129 parent* with a new precommitted protocol, but this result should remain a preserved falsification rather than be tuned until it looks positive.

## Reproduction

From a clean extract of the E130 complete archive (or from an E129 archive extracted into `work/` and the E130 files in `e130/`), Python with `torch`, `numpy`, `scipy`, `scikit-learn`, `pytest`:

```bash
python e130/e130_authentic.py
python -m pytest -q e130/test_e130_authentic.py
```

Note: `e130_authentic.py` **runs fresh E130 training** and will regenerate the E130 child checkpoint/results files. It never writes into `work/`. Seeds, split counts, threshold policy, feedback budget and checkpoint-hash guards are fixed in the source and `PROTOCOL.md`.

### Independent extraction and repeatability audit

A separate clean extraction of the full E130 bundle passed **595/595 artifact checksum checks** and **10/10 focused regression tests**. A complete rerun trained all three E130 child models and produced **byte-identical checkpoint files** to the originally saved child checkpoints:

- Seed 1301: `97c12eed45fa38384110c5d549609ddbdd15390d0e116710979839f6a8f6ae83`
- Seed 1302: `80bbc1940552abead13d191d9f42e2ba9d746993d0861dd071d754ea6d9cded3`
- Seed 1303: `aeb1a7d7cd82f9eca4484e7272de0ab432fe7b8f39a5bfa55cb24a5a115cb72e`

This is a local repeatability check, not independent external replication or a full-repository test. Preserved training logs and output are in `training.log`, `CLEAN_RETRAIN.log`, `TEST.log`, and `results/`.