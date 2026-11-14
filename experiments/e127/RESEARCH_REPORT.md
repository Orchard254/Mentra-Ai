# E127 Research Report — Independent simulator stress and label-free temporal adaptation

## Executive finding

The prior E126 observational source-dependence learner **failed to generalize** to independently implemented delayed-copy, reliability-drift, and common-shock synthetic networks. Its group-reconstruction accuracy fell from 487/540 on immediate relatively stable copying to **49/540 delayed**, **113/540 drifting**, **8/540 common-shock**, **28/540 combined**, and **5/540 no-copy with common shocks**. A fresh new 1,756-param E127 head self-supervised on historical report prediction improved the main shifted tests (352, 442, 128, 275, and 274 respectively), but **lost to a simple non-neural lag-aware Bayesian-likelihood comparison in every main test regime**. On a second after-training RNG confirmation, it lost in all six regimes again. Do not equate dependence with copying or improved source grouping with better final answers.

## Methods and dataset boundaries

The E127 world generator was written separately from the E125 simulator and includes binary temporal truth with 22% persistence, error bursts from an observed-only shared shock process, per-reporter quality shifts after a hidden change point, and directed copying with lags of zero, one or two events. Five reporters are arranged in a hidden generative source DAG for evaluation. Each case has 80 previously verified historical reports and a new unverified current report. Synthetic roots, parents, actual copy lag, source quality and current gold are unavailable to predictors and only inspected after inference. There is no raw language or real social-media provenance in this study.

**E127 training:** 700 independent synthetic networks and 140 dev networks per seed, modes balanced cyclically across six regimes. For each reporter pair in both directions, 48 history events produce 26 engineered observational features (lagged agreement/residuals, historically verified correctness, inferred crowd-level correlated errors, temporal quality drift); future 32 *historically verified* reports train four conditional probability experts: independent, copy lag0, copy lag1, copy lag2. AdamW 350 CPU steps, development predictive NLL selects checkpoint. Three independent seeds 1301/1302/1303. 1,756 **new** trainable neural parameters per seed. Programmed row matching/union-find and a fixed 0.5 threshold turn the learned copying mixture weight into an origin partition. No group-teacher loss, pseudo-labels, or latent origin feature; `test_e127_temporal.py` probes the absence of hidden inputs. Prior E126/E125/E124 checkpoint fingerprints preserved.

**Caveats:** We inspected E126 baseline failures on the new generator *before* developing E127's adaptation objective, so the first E127 test is not independently sealed. Although a second confirmation uses fixed, new random seeds and no further tuning, its generator came from the same authored source as training. We did not test outside this research's synthetic family, and the explicit lag experts bias the architecture toward the new simulator. The statistical baseline and q-threshold sensitivity were constructed after seeing initial E127 performance; their controlled comparison is empirical, not preregistered independent confirmation. The original E105 checkpoint remains missing: this is E106 surrogate ancestry only.

## Full-group scores

The primary six regimes each have 540 networks, 180 newly generated per saved seed.

| Regime | Frozen E126 | E127 q=.5 | Lag-aware classical | post-hoc E127 q=.7 | No-grouping |
|---|---:|---:|---:|---:|---:|
| Immediate copied reports | 487 | 355 | **518** | 500 | 55 |
| Delayed copying | 49 | 352 | **484** | 477 | 61 |
| Reporter reliability drift | 113 | 442 | **530** | 506 | 54 |
| Shared external misleading shocks | 8 | 128 | 252 | 283 | 73 |
| Combined | 28 | 275 | **436** | 416 | 51 |
| **No copying, high shared shocks** | **5** | 274 | 326 | 462 | **540** |

The non-neural comparison fits **no copying group labels**. It evaluates a fixed log Bayes factor between reporter independence and one of three lagged-copy hypotheses and downweights dates where almost all reporters are wrong (observable from previously verified facts); it uses a predeclared cutoff `log BF > 5`. This is a *programmed* temporal attribution rule. It performs better on most tests, and the no-copy regime remains challenging even for it. Retrospectively increasing E127's threshold can reduce false connections, but cannot establish the default model as superior. The `q=.7` result is post-hoc and not the originally deployed policy.

## Second post-training RNG check

Exactly **420 new networks per regime** (140 per lineage), not the same first-examination episodes. Weights, heuristic parameters and thresholds were fixed before this pass, but still within the same authored generator family.

| Regime | E127 q=.5 | E126 frozen | Statistical lag | post-hoc q=.7 |
|---|---:|---:|---:|---:|
| Immediate | 276 | 385 | **384** | 380 |
| Delayed | 280 | 39 | 377 | 383 |
| Drifting | 344 | 73 | **403** | 396 |
| Common shocks | 81 | 1 | 188 | 206 |
| Combined | 213 | 15 | **335** | 318 |
| No copying | 203 | 11 | 251 | 364 |

## Trust decisions (frozen E124)

We also tested generated current binary claims with the truly saved E124 TrustNet, using each grouping technique to form the group's observed history and reports. E124's weights remain unchanged. Answer/abstain thresholds were chosen by **current-answer verified DEV labels** on fresh E127 generator dev episodes; no group labels were used for fitting the E127 or E126 models. Test labels were withheld. Utility: +1 correct confident decision, −3 wrong confident decision, +0.1 abstention.

Mean per-seed utility (120 cases/mode/seed):

| Regime | E127 + frozen E124 | Classical lag + E124 | Independent + E124 |
|---|---:|---:|---:|
| Immediate | 0.2844 | **0.3319** | 0.2744 |
| Delayed | 0.1294 | 0.1372 | **0.2303** |
| Drifting | 0.0556 | 0.0383 | **0.0950** |
| Common shocks | **0.1253** | 0.1175 | 0.0989 |
| Combined | 0.2158 | 0.2297 | **0.2742** |
| No copying | 0.3847 | **0.4258** | 0.3933 |

Trust utility strongly varies across seeds, and an oracle true-origin grouping is **not automatically best** under distribution shift because E124's own calibration is limited. Any strong claim should be conditional on the fixed synthetic evaluator and report decision coverage, wrong-answer counts, and abstentions (available in `results/downstream.json`).

## Integrity and reproducibility

- Models are **real trained PyTorch modules**; `test_e127_temporal.py` verifies optimizer gradients change only the new trainable module. Old E126, E125 and E124 model fingerprints verified unchanged; original ancestor checkpoint binaries retained.
- All three E127 new weights saved in `results/seed_*_temporal.pt` and loaded in `e127_predict.py`. Seed 1301 full 350-update retraining produced an identical saved checkpoint SHA-256: `acfdc7560dcef9d946d285d9c50e54a1c0ea04720f742601978567c3a7a37915`.
- **12 E127 regression tests**, plus **99 inherited tests** in E119–E126, yielded **111/111 local tests passed** on the original environment.
- A full checkpoint archive is provided separately. It includes code, all actual E106–E126 inherited weights, exact E127 checkpoints, full evaluation JSON and a SHA256 manifest. Hosted GitHub Actions are not reported as passed because account credits are exhausted; no integration into `main`.

## Causal-science conclusion

We observed conditional report dependence and learned some time-lagged relationships. We did **not** uniquely identify directed copying as distinct from simultaneous influence by unobserved shared misinformation. Causal identification generally requires further independent information (for example, communication timestamps, known upstream publishers, randomized information interventions, additional independent truth sources). E127 is therefore a **useful falsification of E126's earlier generalization**, not evidence that Mentra has solved general relational reasoning or continual learning.