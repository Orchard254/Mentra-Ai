# Mentra E125 — Supervised hidden-copy-group discovery, not supplied provenance at inference

**Authorization:** User requested autonomous continuation from E124's copied-source trust weakness. Research-only branch, based on E124 draft, no promotion to Academy or `main`.

## Hypothesis
A new small neural model can infer common-origin reporting groups from past time-aligned verified claims *without being told test-time source groups*. These learned groups can be fed into frozen E124's reliability aggregator, improving over treating every reporter as independent. Compare against strong statistical correlation grouping, not only naive vote counting.

## Prior frozen artifacts
From E124 saved checkpoint `seed_{1301,1302,1303}_trust.pt`, in its original saved E106-surrogate research ancestry. `CopyNet` is newly initialized; `TrustNet` and E119–E123 frozen descendants are never optimized. Original E105 canonical Academy checkpoint remains unavailable.

## Task and split
- 5-report synthetic networks with a source history of 48 earlier reports, a verified historical truth sequence, and a heldout current claim. Each origin may spawn a child who copies the parent's past/current reports with high fidelity, sometimes with flips; chains of copies are possible. Independently generated origins can also make correlated mistakes when affected by a common misinformation shock.
- New detector input: 12 handcrafted pairwise historical features, notably residual overlap of previously verified wrong answers and conditional error agreement. **No source IDs, origin labels, copying parents, or current gold answer** enter inference.
- **Teacher-supervised training**: simulator reveals the true common-origin label for source pairs **on TRAIN examples only**. This is NOT unsupervised latent-source discovery or learning to infer who copied whom (direction remains unknown).
- Each run: 1,600 entirely generated train networks, 500 dev networks; actual new `CopyNet` optimization for 350 AdamW steps. Three separate seeds 1301–1303.
- Threshold chosen on dev pairwise F1. Statistical raw-agreement and verified-shared-error correlation thresholds independently chosen on the *same DEV pairs*. Connected-component union-find grouping is **programmed** for all methods.
- Evaluation on 750 independently generated ordinary 5-source networks/seed, 350/seed each for 16-step short histories, 75–88% copy fidelity, 25% independent common misconception, and 7-reporter graphs. All test seeds/samples separate from train/dev; specific source and history strings are newly generated.
- E124 frozen score: dynamically formed inferred groups produce E124 input vectors; thresholds **separately selected on DEV** for each grouping method, using utility **+1 correct, −3 wrong, +0.1 abstain**. Gold source grouping used only as an upper-control. E124 capacity supports up to 5 independent groups; 7-reporter stress measures *group inference only*, not frozen E124 decision.

## Registered evaluation questions
1. What percentage of entire networks have correct common-origin partition (not merely pairwise accuracy)?
2. Does new neural grouping beat statistical shared-error correlation on fresh data?
3. Does E124 decision utility improve when groups are inferred instead of treating all witnesses as independent?
4. Under worse copying quality and independent common shocks, does inference degrade?
5. Do parent checkpoint fingerprints / archived files remain unchanged?

## Metrics and controls
Pairwise same-origin precision/recall/F1, exact network group partition rate, E124 answered/correct/wrong/abstained and utility, raw agreement / residual conditional-error correlation baselines, gold grouping (privileged), independent-source assumption. Post-hoc feature ablation and paired bootstrap are clearly labeled post-hoc, conditional on only 3 model seeds.

## Stop/promotion policy
No merge/promote regardless of impressive synthetic scores. Missing canonical E105 student checkpoint and hosted CI credit means this is a fully **research-only** E106 surrogate. No inference that the system has spontaneously developed reliable source provenance knowledge, real-world trust, or solved catastrophic forgetting.