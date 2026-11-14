# E126 research contract (completed)

**Request:** After E125, try discovering hidden shared-origin relationships **without using copying labels during training**. Retain/freeze all older models, test novel source networks with copying weaknesses and shared misinformation, and compare with classical unsupervised and previously supervised baselines.

## Operational contract

1. **Do not access `Network.roots`, `parents`, `source_p`, or current `gold` in E126 training.** Use synthetic generator only to provide historic reports, verified *previous* truths and future *historical* reports as held-out prediction targets. `test_training_uses_only_historic_observations` substitutes an object without provenance fields and passes.
2. **New weights only.** E126 is an independent 625-parameter neural head per seed. E125 CopyNet and E124 TrustNet weights are loaded and tested unchanged; E125 predictions never provide E126 training targets.
3. **Prediction target:** use predictive negative-log-likelihood of future historical reports under a fixed mixture of a source-copy expert and an independent-error expert. Do not optimize pair labels or test provenance during training or checkpoint selection.
4. **Grouping rule:** fixed `q>=.50`, programmed union-find. Confirm group predictions invariant to latent roots, current answers and hidden source accuracies.
5. **Tests:** main H48; short H16; weak-copy fidelity [.75,.88]; independent common shock .25; seven-source OOD. Report **complete graph exact match**, not just flattering pairwise F1.
6. **Controls:** fixed no-label shared-error correlation, fully nonneural unsupervised mixture-likelihood optimizer, prior **supervised E125** group learner, naive independence, and privileged true origin grouping. Compare downstream to frozen **E124** using real answer/abstain utility, not only source grouping.
7. **No hidden promotion:** all E119–E125 ancestor checkpoint files remain unchanged. Research does not qualify as a real accepted E105 lineage; no direct write to `main`.

## Negative findings that MUST be included

- E126 performs worse on imperfect copying than the simple label-free likelihood optimizer or even a conservative error-correlation rule at source-group recovery.
- E126 group reconstruction around chance (~53.5% exact networks) under common external misinformation; it cannot reliably distinguish copying from a shared hidden cause.
- E126 does not deliver statistically established better decision utility than the label-free likelihood on ordinary cases.
- On weak copies, **naively treating sources as independent** can score higher downstream utility than the learned group partition because E124 itself is calibrated to its training distribution.
- Historical independent truth labels ARE available, so 'unsupervised' means **unsupervised wrt source-group relationships**, not learning without any labeled/verified data.
- The pairwise likelihood expert and union-find are programmed, and the dataset generator is inherited from E125. No real provenance, direction, time-lag, unknown data schema or hidden real-world source graph is inferred.

## Evaluation integrity

The 3 models have distinct seeded training and tests, but are not 3 independent natural-world examinations. Each model's threshold is fixed at .5; downstream answer thresholds use only development **current-truth** labels, not hidden copying groups. All classical comparisons, feature ablations and paired intervals were added *after* the first trained run: label clearly **post-hoc**. Preserve exact RNG seeds, saved checkpoints and full ancestor SHA checks.