# Mentra E125 — Research findings and failed generalization controls

## Research question
Can a new neural learner infer hidden common-origin reporter groups from previously verified report histories, without oracle provenance labels at inference, and use those groups to improve the frozen E124 reliability-weighted answer policy?

**Result:** YES for supervised synthetic common-origin grouping with familiar generator statistics; NO for superiority to a strong classical correlation baseline, robust provenance attribution when independent sources share misconceptions, unsupervised group learning, or online updating of historical knowledge.

## Real neural training and strict lineage
- New model: `CopyNet`, 12 engineered pairwise history features → 32 → 24 → 1; **1,233 trainable parameters per seed**, independently trained in PyTorch (350 AdamW steps) with 1,600 synthetic train source networks and 500 DEV networks per seed. Saved three new `seed_130{1,2,3}_copy.pt` checkpoints.
- Input features include raw historical report agreement, historical incorrect-answer overlap, error covariance/correlation **conditional on earlier independently verified truth**, per-source error rates, error Jaccard and runs of simultaneous errors. **Test source origin labels are absent** from inputs, but the **true pairwise common-origin label IS explicitly supplied in TRAIN**. This is supervised latent grouping, not discovery from wholly unlabeled observations.
- A post-processing **programmed transitive cluster/union-find** turns pair scores into common-origin groups. This does not infer direction of copying, source intent, identity or causal origin in general.
- Real E124 saved `TrustNet` is loaded for each parent seed, `requires_grad=False`, its model fingerprint and file SHA256 verified unchanged after E125 training, and its inferred group inputs built from verified prior outcomes plus the new current report. E119–E123 actual research ancestor models are present unchanged in the archived lineage; combined 85 local tests guard historical competencies. Original E105 Academy checkpoint is unavailable. Research **E106 surrogate** remains the ancestor; this is NOT official Mentra Academy progress.

## Protocol
Five randomly generated reporters each issue past H=48 reports about previously resolved binary events, then one new current claim. A reporter can copy a preceding reporter (copy lineage supports chains), or operate independently with hidden reliability. Common external misinformation sometimes causes independent reporters to share errors. Network copies may suffer stochastic transmission flips. The current gold truth is never given during inference; old verified truths are allowed. Data-generated common-origin information used ONLY to label E125 supervised training and in evaluation/oracle controls. Train/dev/test use entirely distinct random histories/networks. The source feature names and normalization are engineered; training is of a small decision function, not an unrestricted neural learner.

### Complete partition accuracy

| Test (3 runs) | E125 learned | Verified-error correlation | Raw agreement |
|---|---:|---:|---:|
| Ordinary H=48, N=2250 | **2150** | **2157** | 2039 |
| Short H=16, N=1050 | **772** | 733 | 754 |
| Less-faithful copying, N=1050 | **659** | 578 | 365 |
| Frequent shared independent misinformation, N=1050 | **548** | 602 | **812** |
| 7 reporters (outside E124 group capacity), N=1050 | **948** | **954** | 860 |

Thus the neural model learned a useful shared-origin criterion but simple error correlation **beats it on ordinary networks and the larger 7-reporter test**. The naive raw-agreement threshold is a surprisingly strong alternative on shared external confounders: the learned model tends to mistake common independent errors for copying.

### Downstream utility (frozen E124 trust network)

A threshold separately chosen for each method on *DEV* maximizes fixed utility (+1 correct, -3 wrong, +0.1 abstain). On ordinary heldout cases, E125 neural 0.24454 vs statistical correlation 0.24120, ungrouped 0.18796, raw agreement 0.23338, gold-origin input 0.25293. **Paired conditional bootstrap** run independently after initial findings: neural minus correlation **+0.00526**, 95% [−0.00133,+0.01334] (not clearly positive). Neural minus ungrouped **+0.06237**, 95% [+0.01841,+0.10945]. Conditional on only three model initializations, source generator, trained threshold and specific downstream E124 architecture; not population confidence intervals for all possible learners.

Notable stress reversals: neural grouping recovered 81 more complete networks than residual correlation for imperfect copying, yet E124 utility 0.24429 was **worse** than correlation 0.24829. In the independent misconception stress neural complete-group success collapsed to ~52%; E124 utility remained near 0.096 with large irreducible uncertainty. Gold groups are a provenance upper bound, **not** a utility upper bound under distribution shift or a miscalibrated pretrained trust model.

### Feature interventions, post-hoc

| Seed | Normal heldout pair F1 | Shuffle earlier verified truths F1 | Zero conditional shared-error features F1 |
|---|---:|---:|---:|
| 1301 | 0.98093 | 0.93224 | 0.00000 |
| 1302 | 0.97717 | 0.90814 | 0.00000 |
| 1303 | 0.97006 | 0.89966 | 0.00000 |

The second ablation zeros six engineered slots far outside the training distribution; 0 does **not** prove the net requires every slot nor establish causal understanding. Shuffling old verified truth while keeping historical reports fixed is also synthetic feature corruption. Both were devised **after** seeing initial E125 performance and must not be presented as preregistered falsification.

## What works and what is unproven
**Demonstrated:** novel saved neural pair weights can exploit historical shared mistakes to infer teacher-defined common-source equivalence classes on fresh synthetic identities; linked E124 makes conditional trust decisions based on those inferred groups, without changing previous parameters.

**Not demonstrated:** unsupervised correlation discovery from unlabeled data; inferring copying direction/causal influence; truly unseen network processes; invariance to common events affecting unrelated sources; superiority over statistics; independently discovering feature extraction or graph clustering; online lifelong updates; production reliability; or addressing the real canonical E105 student catastrophic-forgetting question.

## Reproducibility
Actual CPU-only PyTorch/NumPy code and saved data/checkpoints in experiment archive. E125 local tests **13 passed**, inherited E119–E124 tests **72 passed**, **85/85 total**. Parent state fingerprints and E124 binary files remained unchanged; 1301 full retrain reproduces the identical saved checkpoint SHA256. Full ZIP includes inherited old weights; GitHub research PR keeps source and JSON logs without binary weights. No verified GitHub Actions. **DRAFT / DO NOT MERGE / DO NOT PROMOTE.**

## Next hypothesis
Try truly **unsupervised** source clustering (no source-pair teacher labels) and robustly distinguish shared copying from independent reactions to common shocks. Use separately authored time-dependent networks, indirect influence direction, and nonstationary source behavior. Compare to residual correlation/conditional independence tests and independent hierarchical Bayes before claiming a neural advantage.