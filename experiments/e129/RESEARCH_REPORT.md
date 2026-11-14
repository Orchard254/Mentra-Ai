# E129 research report — calibrating abstention after E128 failed under probe sparsity

**Verdict: safety improvement in a synthetic third-world exam; not robust causal discovery.** E129 can be trained to reject E128's risky copying claims using source intervention support, but the conservative rule loses the majority of genuine relationships. A logistic-regression classifier on the same features is competitive or better, and an exact randomized test has its own limitations under leakage.

## Preserved context
The saved E128 neural source-dependence model produced **633 false copying links in 270 no-copy networks** from its second simulator and only reconstructed 44/270 complete no-copy graphs. E129 starts from those exact saved weights and trains a small new risk calibrator; all E124–E128 and earlier checkpoint files remain unchanged. The original E105 official learner checkpoint is still missing; research lineage from E106 surrogate, not official Academy.

## Method
- We wrote a third simulator *before training*, fixed SHA256: `2337785cf5b7796b1fc41339e6fcd7059e20561c25f55c6cb940d79859da36fa`. This is a prospective, locally authored holdout rather than an external truly independent benchmark.
- We used a separately written development generator to expose E129 to a range of probe rates, drifts, misleading shocks, and copied/non-copied sources. The E129 neural gate uses 38 human-designed features, E128 frozen mixture output and exact lag-evidence statistics. It **learns from supervised true copying edge labels**, 945 train +420 dev networks per seed, whereas E128 had no copying labels. Three independent new 1,793-param MLPs, 350 AdamW updates each, dev BCE checkpoint selection.
- A logistic regression on *the same labelled development examples* is a strong parameter-learning baseline. The E128 original q>=0.5 is a frozen uncalibrated baseline. A Bonferroni adjusted one-sided binomial test on randomized 0/1 canary matches is a label-free statistical baseline, but its validity assumes isolated probes and does not prove direction when broadcast leaks exist.
- All three neural and logistic decision thresholds are selected **only on DEV**: 0 source accusations on dev no-copy and broadcast; overall false negative-pair assertions <=0.15%. E129 values saved: 0.96278, 0.95334, 0.91139. For especially conservative decisions we **programmed** a conjunction of neural threshold, p<0.05/60, and minimum five probes.
- Third simulator differs in truth persistence, reliability random walks, interventions, long shocks and two-hop parent graph; five sources, 260 events. Evaluate only after saving calibrator weights and thresholds. Three source lineages × 90 new networks × eight modes =2,160 networks, 43,200 possible directed edges and 3,071 genuine directed copy edges.

## Results, important negative controls

| Method | True edges asserted | False edges asserted | No-copy networks with ≥1 false accusation (810 total) |
|---|---:|---:|---:|
| Frozen E128 | **2,962** | **6,145** | **751** |
| E129 neural | 2,395 | 102 | 26 |
| Logistic regression | **2,523** | 113 | 27 |
| Fixed exact randomization | 1,430 | 43 | 8 |
| Conjunctive E129 + exact | **1,401** | **16** | **2** |

At the original recall-oriented threshold, E128 retrieved **96.5%** of genuine links while making enormous numbers of false claims. The new neural learned calibrator retrieves **78.0%** of true edges with 102 false claims. A simple logistic regression retrieves **82.2%** of true edges with 113 false claims. The strict learned-plus-statistical policy retrieves **45.6%** of true edges and makes 16 false claims (including two falsely accused no-copy networks). Nonclaims are *abstentions*, not assertions of independence. Correct exact directed graph rates are 549, 1,583, 1,638, 1,177 and 1,177 of 2,160 respectively.

**Important separate findings:** In the most difficult *near-unobservable* zero-copy case, even the learned calibrated neural gate still invents **31 false directed links** across 270 networks. The conjunctive evidence threshold makes **none** in that mode, but it also fails to recover many real sparse copy edges in other modes. In the hidden broadcast-leak case, both the exact test and gated neural can still assert nonexistent direct edges. E129 has not solved unknown intervention contamination.

## Reproducibility and scientific boundaries
- Saved actual E128 checkpoint hashes checked before and after, all inherited E119–E128 regressions and new E129 tests run; test scripts never train or alter older heads.
- Third simulator code SHA burned into the saved training checkpoint **before** any sealed-test scoring; the evaluation script refuses to run if file hash changes. Training script imports only development generator, never the sealed generator module.
- All test data are **synthetic** and all generators authored within this interaction, with no outside team verifying the precommitted test or independent real-world source records. The additional neural calibration is **supervised** by copy-graph labels.
- Decision costs are asymmetric; there is no empirically established safe threshold for deployment. A no-copy source can be falsely accused when canaries are leaked, even under an isolated randomized hypothesis-test model.
- Statistical baselines and architected exact-evidence checks remain essential; no proof of autonomous semantic causal inference, online weight adaptation, natural-language generalization or solved catastrophic forgetting.

**Research-only, draft PR. No merge or promotion to Mentra's `main` or official Academy student.**