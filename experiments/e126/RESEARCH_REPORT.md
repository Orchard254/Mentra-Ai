# E126 Research report — source-dependence learning without copying-pair labels

## Question
Can Mentra learn previously untaught relationships among information sources from observed reporting history without a teacher identifying which reporter copied whom?

**Operational answer:** Yes in a *narrow self-supervised synthetic setting*. A newly trained neural model forms dependency clusters that recover 1,269/1,350 complete heldout 5-source networks with **no pair provenance labels in the training loss or model selection**, while the older explicitly supervised E125 CopyNet recovers 1,285/1,350 of the same networks. This does **not** establish causality, true unsupervised world-learning, or superiority over all statistical alternatives.

## What is genuinely new
- E125 used *true source-pair relationship labels* to train its 1,233-parameter CopyNet via BCE. **E126 never trains on copying labels**. It learns one 625-parameter neural mixture coefficient from a masked **report reconstruction/prediction** objective.
- Actual training gradient uses **earlier independently verified report outcomes** to encode whether each source was right or wrong; the target is a *different held-out report*, not a group identity. There are still verified **fact labels**. No entirely unlabeled, real-world unsupervised learning claim.
- New model initialized afresh; E124/E125 and all E106–E123 upstream weights remain frozen, not retrained or overwritten.
- E126 inferencer yields a pairwise dependence score, thresholded at .5 and grouped by an explicitly programmed transitive connected-component algorithm. It does not infer copy direction, and connected components can merge through one wrong edge.

## Protocol
- Three actual PyTorch CPU runs, seeds **1301, 1302, 1303**. New 625 parameters, 450 updates with AdamW. Checkpoint selected by predictive dev NLL only (steps divisible by 25). 1,100 train networks and 250 dev networks per seed, 5 reporters and 48 known historical outcomes; two random 32/16 train splits/network.
- Features engineered from 32 observed history events: 12 earlier E125 statistical attributes (raw agreement, both-err likelihood, error Pearson coefficient, Jaccard, two source error rates, conditional overlaps and local temporal co-errors). Asymmetric pair coordinates averaged to make source dependence symmetric.
- Target: predicting one reporter's error on each of 16 heldout historical events when seeing another reporter's result on that event. Mixture probability `q * (0.06 + 0.88*error_a) + (1-q)*prior_error_b` with Beta-smoothed prior. `q` is learned via differentiable report NLL. The **two experts and mixing form were engineered**, inspired by the synthetic copying process.
- Five primary tests: 450 new networks/seed from different RNG streams, same E125 synthetic simulator family, conditions normal/short history/weak-copy/high common-shock/7 reporters. Source roots available ONLY to scorer. Group threshold `q>=.50` fixed a priori without group labels. Separate 420-network/seed developer set picks downstream E124 answer/abstention cutoff, never source grouping cutoff.
- E125 supervised weights and its DEV pair-label-chosen threshold are used **only for baseline**. True-root oracle is evaluation only; neither E126's training nor its inference reads true roots.

## Results: complete groups on 1,350 new networks per setting

| Setting | E126 unsupervised-with-respect-to-origins | E125 supervised with origin labels | Classical no-label Pearson threshold |
|---|---:|---:|---:|
| Normal H48 | **1,269** | 1,285 | 1,074 |
| Short history H16 | **1,003** | 1,015 | 1,038 |
| Low-copy fidelity .75–.88 | **804** | 838 | **947** |
| Shared independent misinformation .25 | **722** | 689 | 339 |
| 7 reporters (E124 inference not applicable) | **1,220** | 1,237 | 917 |

The key scientific limitation is **identifiability**. A copied source and an independent source exposed to identical external misinformation can have indistinguishable observational error patterns. The model is not discovering a causal origin graph from interventional evidence.

## Strong no-label statistical baseline
A post-hoc nonneural source-dependence estimator optimizes the same general copy-vs-independent report likelihood over 81 candidate mixture coefficients for each pair, using only historic reports and verified prior truth. It uses **zero copying labels** and the same fixed .5 grouping threshold. On separately summarized 900-case settings (3 seeds x 300):

| Setting | E126 neural | No-label likelihood optimizer |
|---|---:|---:|
| Normal | **841** | 819 |
| Short histories | **669** | 607 |
| Weak copies | 533 | **611** |
| Common-shock | **482** | 378 |

The controls were developed **after** inspecting E126. Under the 1,050-case/setting post-hoc matched bootstrap, the normal exact-group difference E126 minus likelihood is +0.02476 [0.01524,0.03619]; weak copying is **−0.09048** [−0.11333,−0.06857]. There is no established downstream utility advantage, ordinary E126 minus likelihood **−0.00086** [−0.00600,+0.00429]. These intervals are conditional on three initialized models, synthetic generator and method selection; not externally sealed.

## Frozen E124 decision utility and failure of 'better groups = better answers'
Decision utility: +1 correct confident answer, −3 wrong confident answer, +.1 abstention.

| Primary condition | E126 grouped + E124 | Supervised E125 + E124 | Independent-origin naive + E124 | True source groups + E124 |
|---|---:|---:|---:|---:|
| Normal | **.24896** | .25326 | .23118 | .26029 |
| Short | **.21645** | .22378 | .16111 | .24037 |
| Weak copy | **.19918** | .20941 | **.21696** | .20807 |
| Shared misinformation | **.11985** | .12082 | .07674 | **.09126** |

Even correct grouping can produce a lower decision utility when frozen E124 is miscalibrated on new data. In common-shock cases, an imperfect grouping yields slightly better utility than oracle source grouping. That does **not** mean the grouping is scientifically better; it reveals unreliable trust calibration under dataset shift. In low fidelity, ungrouped reports sometimes make more practical decisions than E126 grouping.

## Ablations and error-source dependence
Separate **post-hoc** 250-networks/seed (750 total):
- Compare normal learned dependence against shuffling earlier verified truths and holding reports fixed.
- Erase engineered coincidence/error-correlation features while retaining raw agreement and individual reliability.
- Untrained same-architecture network.
- Nonneural label-free likelihood.

Exact metrics, source partitions and retained failure patterns are in `results/controls.json`. The test suite additionally substitutes a label-free `NoLabels` source object during data preparation and explicitly tampers with hidden roots, latent reliabilities, copying parent IDs and the current target truth: **E126 grouping must remain unchanged**.

## Integrity, interpretation, and next falsification

All earlier E124 and E125 checkpoints are loaded directly from their actual saved files and frozen. E126 is **one newly trained neural dependency head** per lineage, not E125 supervised labels copied into pseudo-targets. E125 and E124 remain comparison/inference components. The full inherited archive includes actual E106-surrogate model ancestry, **not** the missing original E105 Academy model.

The original group generator is unchanged from E125, so the evidence does not show transfer to an independent simulator or natural human-reporting system. The estimator assumes verified historic facts, a fixed number of binary states, a programmed mixture copy/independent likelihood, and union-find grouping. A strong test would introduce random nonstationary reporting environments with hidden common causes, temporal lag, unreliable verifiers and exogenous interventions, with no source labels or generator assumptions shared with training.

**Conclusion:** E126 demonstrates *label-free supervised-by-observation dependency learning* (self-supervised with fact verification) and frozen downstream reuse. It has not shown reliable causal copying discovery, autonomous inference in free language, online plasticity of earlier skills, or a solution to catastrophic forgetting. Do not merge or promote.