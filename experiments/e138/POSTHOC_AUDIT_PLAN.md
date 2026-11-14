# E138 post-primary audit — frozen BEFORE auxiliary controls

2026-11-14. The preregistered experiment has already finished. The following are **post-hoc diagnostics**, not changes to the original result or qualification gates.

Observed raw original outcome on fixed reused paraphrase inventory: neural seeds17/29/41 1.0000,1.0000,0.99733 on fresh entity names after deterministic A/B normalization; all three failed the unseen-lexical-paraphrase stress (0.10167,0.25417,0.21333). Original negation diagnostic generated non-grammatical 'enta does not admires entb'; therefore its score must not be treated as valid negation competence.

Before performing new diagnostics we now FIX the following checks:
1. **Non-neural observation graph baseline**. Create a graph of normalized sentence types; connect the three sentence types co-observed in each training event. For a novel-entity six-choice prompt, map each sentence to its connected component and select any candidate in the same component. Record component count, ambiguities, unrecognized phrases and accuracy. No latent relation labels.
2. **Shuffled co-observation negative control**. Train one otherwise-identical seed17 model with positives made from two DIFFERENT random event groups (rather than same event) using identical 800 steps and hyperparameters. Retain all original models. Evaluate the SAME frozen 3,000 matching questions; no selection of favorable seed.
3. **Grammatical negation stress**. On the existing saved seed17/29/41 model embeddings, compare a true positive to 'it is not true that [original active relation]' negatives for 1,200 deterministic queries. This is stylistically new and negation cue is untrained; no weight updates. Do not infer human-level logical negation from the original malformed stress.
4. **Audit textual leakage**. Count fraction of *normalized* primary test queries present verbatim in training sentence inventory. Also audit train/test invented entity identifier overlap.

No hyperparameter changes, fresh model selection or acceptance-gate revision. Positive learning was from group provenance supplied by the generator, a significant external supervision signal; entity normalization programmed. Conclude based on these controls, even if they negate the promising apparent result.
