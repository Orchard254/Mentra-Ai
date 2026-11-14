# Mentra E126 — Self-supervised hidden-source dependence

**Research result:** E126 is a **new, trained neural model**, initialized independently, which can cluster historical reporters by likely common information origin **without being taught source-pair/copying labels**. Its only training target is a reporter's *observed report* on earlier verified events held out of its input history. It learns a conditional-dependence score, not a verified copying direction or causality.

**Scientific scope:** synthetic binary reporters, externally verified historical answers, engineered shared-error features, programmed copy/no-copy likelihood mixture, and programmed union-find clustering. **Original E105 model is not available**; this research continues E106 surrogate frozen ancestry, not an Academy-qualified student. **Do not merge into `main` or claim autonomous reasoning, zero-supervision, or solved catastrophic forgetting.**

## Setup / model

- Old real saved **E124 TrustNet** and **E125 supervised CopyNet** loaded from checkpoints; **unchanged, frozen**. The E125 model is a privileged **trained-on-copy-labels comparison**, not a teacher for E126.
- E126 adds **625 trainable neural parameters per seed** (1301/1302/1303) in `DependenceNet`.
- Model inputs: 12 engineered conditional-error statistics computed using 32 earlier reports and their externally verified answers. Preprocessing symmetrizes the two reporter positions.
- Self-supervised learning target: the second reporter's **16 withheld historical error events**, conditioned on the first reporter's errors and the second reporter's estimated own failure rate. This is a *report-prediction* loss, **not a same-origin classification loss**.
- 1,100 synthetic training source networks/seed, 2 random splits/network, 5 reporters, 20 directed reporter pairs/split; 250 independent development networks/seed; 450 AdamW updates; save best predictive dev likelihood at 25-step intervals.
- Group decision: a **fixed `p >= 0.50` learned-dependence threshold** and conventional connected-components grouping. Neither learning, checkpoint selection nor this threshold uses copying labels. E126 inference sees **only observed prior reports and verified prior truths**, never source group truth, current answer, latent reliability, or copying parents.
- A downstream frozen **E124 TrustNet** then scores the current reporter claims after using E126's groups. Its *answer/abstention threshold* is selected by known developer-set utility and **verified development answers**; this decision calibration does not supervise copying classification.

## Primary heldout results (three model lineages x 450 entirely new synthetic networks)

Number of **whole networks whose complete source grouping is exactly correct**:

| Challenge | E126 label-free-trained | E125 prior supervised | Fixed label-free correlation cutoff |
|:--|--:|--:|--:|
| Normal 5-source, 48 verified historical events | **1,269/1,350 (94.0%)** | 1,285/1,350 (95.2%) | 1,074/1,350 (79.6%) |
| Short 16-event histories | **1,003/1,350 (74.3%)** | 1,015/1,350 (75.2%) | 1,038/1,350 (76.9%) |
| Low-fidelity copying, 75–88% | **804/1,350 (59.6%)** | 838/1,350 (62.1%) | 947/1,350 (70.1%) |
| Independent groups affected by shared misleading event | **722/1,350 (53.5%)** | 689/1,350 (51.0%) | 339/1,350 (25.1%) |
| 7 source nodes, 48 histories (no E124 downstream due 5-group capacity) | **1,220/1,350 (90.4%)** | 1,237/1,350 (91.6%) | 917/1,350 (67.9%) |

The *same* E125 synthetic data generator was reused, with distinct per-split RNG seeds. These are not natural datasets or an independent test author. Positive results are from a setting closely matched to the designed copy/no-copy loss.

## Stronger *nonneural, label-free* comparison (added after initial test)

`E126_CONTROLS.py` fits each pair's dependence coefficient directly by maximizing a simple **two-expert likelihood over the observed historical reports**, with NO group labels, 81 fixed coefficients, and grouping cutoff 0.5. Same synthetic network cases:

| Challenge | E126 | Nonneural label-free likelihood |
|---|---:|---:|
| Ordinary (3 x 300 cases) | **841/900** | 819/900 |
| Short histories | **669/900** | 607/900 |
| Weak copying | 533/900 | **611/900** |
| Shared external misinformation | **482/900** | 378/900 |

These are **post-hoc** comparisons, not preregistered examinations. The chosen likelihood experts are related to those in E126's neural architecture.

## E124 downstream decisions: important negative finding

We use fixed utility **+1 for a correct confident answer, −3 for a confident wrong answer, +0.1 for abstention**. Each grouping method uses its own development-selected decision threshold (no hidden copying labels for E126 or its unsupervised controls).

Average E126 utilities on the 3 x 450 primary suites:

| Challenge | E126 | E125 supervised grouping | No grouping (treat independent) |
|---|---:|---:|---:|
| Ordinary | 0.2490 | 0.2533 | 0.2312 |
| Short history | 0.2164 | 0.2238 | 0.1611 |
| Weak copying | **0.1992** | 0.2094 | **0.2170** |
| Shared misinformation | 0.1199 | 0.1208 | 0.0767 |

Accurately reconstructing groups does **not guarantee higher decision utility** when the frozen E124 trust model is miscalibrated. In particular, **no grouping beat E126 in the weak-copy test**. Another pathology: privileged gold grouping had **0.0913** utility in common-misinformation cases, worse than some imperfect groupings. Do not confuse a better lucky downstream score with more accurate origin inference.

A separate **1,050-case/condition** post-hoc paired bootstrap (`results/paired.json`) gave E126 vs nonneural likelihood ordinary exact-group advantage **+0.0248** [0.0152,0.0362], but downstream utility difference **−0.0009** [−0.0060,0.0043], which includes zero. Across weak copying the simple likelihood is significantly better at clustering. Intervals are conditional on the 3 selected model seeds, generator, and retrospective comparisons; they do **not** establish external generalization.

## Checkpoints, source and tests

- `e126_unsupervised.py`: model, observables-only synthetic history views, optimizer, held-out tasks, unchanged parent checkpoints, saved model loader.
- `E126_CONTROLS.py`: label-free nonneural likelihood, feature ablations and imperfect-copy/shock stress.
- `E126_PAIRED.py`: matched per-case decision utility and exact-group bootstrap.
- `e126_predict.py`: **no-source-label** working inference CLI; `--audit` reveals heldout simulator provenance *after* inference.
- `test_e126_unsupervised.py`: real-gradient, absence-of-source-label, old-weight-freeze, learned-vs-untrained, test splits and numerical regressions.
- `results/seed_*_unsupervised.pt`: exact three trained models.
- `results/summary.json`, `results/controls.json`, `results/paired.json` and three per-seed reports: complete results and controls.

Example:

```bash
cd mentra_e126
python e126_predict.py --seed 1301 --episode 17
python e126_predict.py --seed 1301 --episode 17 --audit
python -m pytest -q test_e126_unsupervised.py
```

E126 was **not** trained with E125's supervised `CopyNet` output, even as a pseudo-label. E125 remains a benchmark and E124 is queried after source grouping.

**Verdict:** statistically meaningful **source-dependence learning without provenance supervision** in synthetic histories. The model still needs verified outcomes, preengineered features and a copying-likelihood assumption, fails on confounded sources, and does not surpass all classical alternatives or prove independent causal source discovery.