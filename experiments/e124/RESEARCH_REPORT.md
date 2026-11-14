# E124 research report — supervised reliability-aware evidence aggregation

## Hypothesis and result

A neural model trained on many source-reliability cases should learn to reduce trust in repeated reports from the **same** underlying origin and use old verified performance to adjust trust in new claims. The model was genuinely trained for 500 AdamW steps with **2,425 new parameters per seed**, using saved PyTorch checkpoints. The previously trained Mentra research models were all frozen. The experiment **partially supports** the hypothesis in a synthetic binary domain; it **does not** show autonomous detection of hidden copied sources or outperform a statistical trust model generally.

## Actual evaluated design

- Three seeds: 1301, 1302, 1303. Each new model trained on 12,500 standard, 3,125 duplicate-heavy synthetic episodes and validated on 2,500 separately generated episodes. Copy multiplicity and reliability varied. Test source identifiers and current truth labels are new.
- Every synthetic origin has an unobserved Bernoulli reliability parameter. The model sees only a smoothed success ratio and number of previously verified cases, the current reported binary claim, copy count, within-origin agreement, and the **supplied provenance grouping**. It never sees the current correct label, hidden reliability or oracle during inference.
- One neural shared per-origin encoder → summed source representations → binary confidence head. Supervised binary truth BCE. Early best checkpoint selected using dev Brier; decision threshold selected on DEV under (+1 correct, −3 wrong, +0.1 abstain) to reduce overconfident harm.
- Test decisions are compared with: (1) raw majority counting every copy, (2) equally weighted deduplicated origins, (3) an **empirical Beta-smoothed log-odds calculation per independent origin**, and (4) a privileged Bayes approximation using hidden true origin reliabilities (**upper-reference only**). Controls set their own abstention threshold on the same DEV data.

## Full pooled results (source trust only; three separate heldout episode batches)

| Set | Method | Answered | Correct answers | Wrong answers | Abstained | Utility | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Ordinary (9,600) | E124 trained | 4,822 | 4,339 | 483 | 4,778 | .3508 | .1528 |
| Ordinary (9,600) | Empirical Beta | 4,747 | 4,283 | 464 | 4,853 | **.3517** | .1542 |
| Duplicated source (6,600) | E124 trained | 4,589 | 4,304 | 285 | 2,011 | **.5530** | .1111 |
| Duplicated source (6,600) | Empirical Beta | 4,638 | 4,294 | 344 | 1,962 | .5240 | .1147 |
| Duplicated source (6,600) | Raw copied votes | 5,091 | 2,733 | 2,358 | 1,509 | **−.6349** | .5291 |
| Five-source test (6,000) | E124 trained | 3,241 | 2,945 | 296 | 2,759 | .3888 | .1456 |
| Five-source test (6,000) | Empirical Beta | 3,226 | 2,931 | 295 | 2,774 | .3872 | .1473 |
| Short history (6,600) | E124 trained | 2,848 | 2,464 | 384 | 3,752 | **.2556** | .1778 |
| Short history (6,600) | Empirical Beta | 2,850 | 2,414 | 436 | 3,750 | .2244 | .1849 |

- Privileged latent-p oracle Brier across three seeds: ordinary .1439, duplicated .1045, five sources .1355, short histories .1427. It is *not available at inference*.
- E124's standard utility minus Beta: −0.00089 paired bootstrap 95% [−0.01113,.00964] → no credible evidence of advantage on the main distribution. Copied: +.02908 [.01759,.04040]; short histories: +.03124 [.01335,.04985]. These bootstraps condition on three selected models and approximate episode independence, **not** proof of broad statistical transfer.

## Trust interventions (post hoc, not independently sealed)

**Provenance discovery simulated, not learned:** in each of 1,000 new positive-reliability copied-source cases per seed, duplicate reports were *falsely represented as independent sources*, then supplied with the correct shared origin. For 92.2–94.7% of the cases E124 reduced its trust in the copied claim in the expected direction upon correcting metadata. When that origin was wrong, mean apparent support fell from .40–.43 (false independence) to .30–.33 (correct grouping). **There is no learned algorithm for discovering origin ID equivalence.** A hand-coded grouping function forms the model's input.

**Observed history revised without new weights:** in 300 new cases/seed, source 0's historical success rate was counterfactually increased to 95% while all claims were held fixed. Mean absolute output-posterior change was .227, .224, .253 (about .235 pooled), and 670/900 cases moved by >.10. This shows within-inference adaptability to provided history, not online optimizer-driven learning.

## Earlier skills actually used / not used

The experiment restored the genuine exact saved E119 relationship/source and type heads, E121 graph-row selector and E123 evidence-gate checkpoint. All frozen SHA256 snapshots and model-state fingerprints remained unchanged. A secondary 960-case graph replay used the **frozen E121 learned matcher** and a **hand-coded next-edge/endpoint rule**, then applied E124's trained trust posterior at each located endpoint. Route-node agreement: 960/960. E124 answered 478/960; 433 correct, 45 confidently wrong; 482 abstained. **Do not mistake correct routing for fully learned autonomous planning.** The saved E123 gate is retained for regression but NOT the decision engine for this replay.

These are synthetic binary answer labels, not new open-vocabulary entities. E124's reported scores cannot be directly compared to E123's earlier graph-case accuracies because the tasks and denominators differ. In particular, claims such as “E124 solved E123's 92/186 duplicate problem” would be unsupported.

## Limitations, leakage and competing software

1. **Source groups are supplied**. A model that genuinely detects correlation from raw observations was not trained or tested. The evidence data generator supplies an oracle-quality provenance partition.
2. **Source histories are sampled per synthetic episode**, not retained as durable user-recorded memory across a long real-world training sequence. E124 uses their summarized prior outcome counts; labels are supervised by current truth on training episodes.
3. Only a **binary unknown fact**, known group IDs and iid synthetic reliability families. There is no provenance fraud, false past verification, coordinated collusion, natural language semantics or hidden same-origin copying without metadata.
4. The neural DeepSets architecture explicitly encourages origin-level aggregation, just as E121 hardcodes repeated hops. The empirical Beta baseline is nearly tied or sometimes better. A source-counting heuristic is much worse but is an intentionally naive baseline.
5. The choice of task generator and reliability families was made by the experimenter, with post-hoc stress tests and bootstrap analyses. A heldout pseudorandom seed is not a prospectively sealed independent exam. There are only three model seeds.
6. Original E105 / accepted Academy student binary checkpoint remains unavailable; all saved lineage is E106 surrogate research. Previous weights are frozen, but freezing by itself is **not proof of autonomous continual learning**.
7. Local CPU PyTorch/pytest tests pass; hosted GitHub Actions and broad repo CI are NOT verified. This PR must remain draft, not merged/promoted.

## Next falsification

Remove the supplied perfect provenance partition. Provide a long stream of verified and unverified reports, allow sources to secretly copy each other, and ask a learner to infer the source dependency graph from observed co-variation before making an answer/abstain decision. Compare against standard online Bayesian hierarchical or graph statistical methods, with genuinely new source networks and adversarial shifts.

**Verdict:** E124 learns to use provided provenance and verified historical reliability to calibrate trust on a synthetic binary task; copied-origin mistakes improve substantially over naive vote counting, modestly over a strong statistical baseline under some conditions. **Hidden-correlation discovery, true online updating, semantic reasoning and solved catastrophic forgetting remain unproven.**