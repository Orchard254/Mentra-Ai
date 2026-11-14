# E129 — Evidence calibration, selective copying claims, and abstention

**Status: research-only, negative controls preserved.** All frozen parent checkpoints are the saved prior artifacts, not recreated proxies. The original official E105 Academy student remains unavailable; E129 is built on the E106-surrogate experiment lineage. Its 1,793 new parameters per seed are not merged or qualified for production.

## Why this experiment
E128 could recognize the response to randomized source-specific facts, but under a separate sparse-probe simulator it invented hundreds of copying links on *no-copy* networks. E129 tests the principle that **uncertain edges should be left unasserted**, not forced into a relationship graph.

## Protocol / provenance
- New calibration environment: `e129_dev_world.py`, seven synthetic conditions, 240-event histories. Three saved E128 seeds 1301–1303 are loaded with exact fingerprint checks and kept frozen.
- New head: `EvidenceGate`: 38 observable features, MLP 38→32→16→1, **1,793 trainable parameters**, 350 AdamW updates/seed. Parent E128 probabilities and probe-count/lag-evidence statistics are **features only**. Supervision: direct-source copying labels on E129 TRAIN and DEV (unlike E128's label-free training).
- Each head trains on **945 source networks** and selects the checkpoint and threshold on **420 development networks**. Thresholds must have zero false-source claims on no-copy and broadcast development examples and at most 0.15% false negative-pair assertions across the rest. A logistic-regression control uses identical features and labels.
- The code-distinct **third simulator**, `e129_sealed_world.py`, was written and hashed *before* model training (`2337785cf5b7796b1fc41339e6fcd7059e20561c25f55c6cb940d79859da36fa`). No model was tuned on its outcomes. However both simulators are written by this assistant in this study; this is **not an independently authored or externally sealed test**.
- Third-simulator modes: clear copying, sparse interventions, drifting reliability, common misleading shocks, two-hop dependencies, *no copying*, hidden broadcast probe leaks with no copying, and unobservable (very sparse probes) no-copy case. Five reporters, 260 events each, anonymous shuffled identities and 20 possible directed edges per network.

## Main results (three models, new test generator, thresholds frozen)

| Method | True links detected / 3,071 | False links asserted | No-copy networks with ≥1 false assertion / 810 | Correct full graphs / 2,160 |
|---|---:|---:|---:|---:|
| Original frozen E128 0.50 decision | 2,962 | **6,145** | **751** | 549 |
| New E129 neural dev-calibrated | 2,395 | 102 | 26 | 1,583 |
| Supervised logistic regression control | **2,523** | 113 | 27 | **1,638** |
| Bonferroni exact randomization | 1,430 | 43 | 8 | 1,177 |
| E129 neural **AND** strict exact support | **1,401** | **16** | **2** | 1,177 |

The combined approach demands all of: new neural confidence over its DEV-chosen threshold (0.91–0.96), a familywise-adjusted exact binomial p-value < 0.05/60, and at least five observed interventions for the selected lag. This is a **programmed safeguards layer** atop the newly learned neural gate; it does not learn the existence of the exact test. It sacrifices many recoverable edges to minimize false accusations. The original E128 approach has higher recall but unacceptable false assertions. A simple logistic regression detects more real edges than E129 neural at similar false-alarm rates.

### Detailed third-world cases

| Mode (270 networks each) | E129 neural TP/FP | E129+exact TP/FP | Original E128 FP |
|---|---:|---:|---:|
| Clear copying | 626 / 3 | 589 / 2 | 9 |
| Sparse interventions | 390 / 6 | 140 / 0 | 742 |
| Reliability drift | 497 / 12 | 259 / 2 | 358 |
| Shared misleading events | 429 / 12 | 177 / 0 | 455 |
| Two-hop copying | 453 / 31 | 236 / 10 | 497 |
| No copying | 0 / 1 | 0 / 1 | 834 |
| No copying + hidden probe leak | 0 / 6 | 0 / 1 | 876 |
| No copying + near-unobservable probes | 0 / 31 | 0 / 0 | 2,374 |

A **near-zero false accusation rate is not zero**, and with genuinely unobserved probe broadcasting direct copying is not causally identifiable from the probe response alone.

## Run
From the **archive root**, with CPU PyTorch, NumPy, SciPy, scikit-learn, pytest installed:

```bash
python mentra_e129/e129_predict.py --seed 1301 --mode no_copy --episode 17 --audit
python mentra_e129/e129_predict.py --seed 1302 --mode sparse --episode 10 --method e129_neural --audit
python mentra_e129/e129_evaluate.py --per-mode 90
pytest -q mentra_e129/test_e129_calibration.py
```

Retrain with `python mentra_e129/e129_calibration.py --seed 1301`. Retraining writes only **E129** checkpoint, not any parent checkpoint.

## What this is NOT
- Not a guarantee of causal attribution or proof that two sources are actually copying in the real world.
- Not unsupervised learning of source reliability: E129 explicitly uses true copy-edge **teacher labels** on E129 train/dev. The earlier E128 detection head remains label-free but fails badly under sparse shift.
- Not independent external validation, resolved catastrophic forgetting, full repo CI, or official Academy single-student continual learning.
- Not proof neural methods beat ordinary statistics: the logistic control is stronger in recovery while the exact test offers a transparent conservative bound under its assumptions.

**Next falsification:** a genuinely external precommitted test with interference/hidden broadcasts and partial verified ground truth; report selective prediction risk, false directed-edge accusations, and abstention separately. Do not treat non-assertion as proof of independence.