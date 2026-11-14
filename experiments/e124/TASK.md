# E124 Task contract — learn source reliability and shared-origin trust

**Owner instruction:** After E123's poor performance on duplicate testimony and lowered confidence, experiment with a learned source-reliability model that can revise trust after learning sources are correlated. Keep ALL prior weights frozen; evaluate actual trained models and controls. This is a research-only surrogate study, not an approved Academy skill.

## Hypothesis
A small supervised neural trust model, given earlier verified outcomes per source plus structured provenance information, can learn to combine a variable number of reports without overcounting copies. Test unseen synthetic sources and facts, confidence revision under counterfactual history/provenance changes, and bounded reuse with saved frozen E121 graph matcher.

## Protocol before evaluation

- Use saved E123 archive as exact inherited ancestry: E106 surrogate→E119/E120/E121/E122/E123 and all intermediate model files, unchanged. E124 optimizes only `TrustNet` (2,425 parameters) per seed 1301, 1302, 1303.
- Generate synthetic independent source origins. Hidden reliability `p` sampled roughly 0.24–0.96, including adversarial p < 0.5. Each source supplies 10–40 **earlier** independently verified binary decisions, aggregated to past correct counts; no label for the current test is included in inputs.
- Several reports may copy one underlying origin. Source **provenance group IDs are supplied** by a perfect synthetic metadata channel; grouping by origin is a programmed preprocessor. The new net receives groupwise claim, smoothed empirical reliability, history sample count, copy count and within-group disagreement, never raw source IDs, target labels or latent p.
- DeepSets shared neural row encoder, sum pool, train with current truth as **supervised binary label**; choose checkpoint on DEV Brier, and abstain threshold on DEV utility: +1 correct, −3 wrong, +0.1 abstain.
- Three separately initialized learners, each with 12,500 standard episodes + 3,125 duplicate-heavy episodes; 500 optimizer updates; 2,500 dev episodes. Three independent holdout RNG streams. All new source IDs per sample.
- Tests: standard heldout 3,200 cases/seed; heavy copied-origin 2,200/seed; five independent origins 2,000/seed (training used at most 4); short verified histories 2,200/seed (3–7 old items vs 10–40 during training).
- Compare raw per-report vote, origin-deduplicated majority, Beta-smoothed empirically weighted origin log odds, and **privileged** latent-p Bayesian reference (only diagnostic, inaccessible to inference). Each baseline's abstention threshold is independently chosen on the exact same DEV examples.
- Perform *post hoc* counterfactuals: split an origin into two **falsely independent** groups then restore its shared provenance, or alter historical verified success rate while freezing current reports. These tests were designed after seeing primary test numbers, not prospectively preregistered.
- Optional E121 graph replay: frozen learned E121 row scorer proposes edges; a **hard-coded** similarity matching rule traverses them. E124 scores evidence *only at the located endpoint*. The graph path length and truth are not passed to inference, but the terminal routing scaffold is not learned by E124. Evaluate strict node correctness separately from answer quality.

## Non-negotiable baselines and claim limits

- The original E105/Academy accepted student checkpoint is unavailable: **E124 is a continuation of the E106 research surrogate**, not evidence of qualified single-student continual learning.
- No learner discovers source correlation autonomously; provenance is **provided by input metadata**. It is a synthetic binary task, no multilingual/general semantic understanding, no real-world trustworthiness.
- Use the exact statistical reliability-aware baseline prominently, even if it ties/wins. Use paired bootstrap conditional on the three fixed trained seeds (not a comprehensive model uncertainty interval).
- Full-repo GitHub Actions cannot be assumed passing; PR must be draft, unmerged, stacked on draft E123. No promotion or assertion that catastrophic forgetting is solved.