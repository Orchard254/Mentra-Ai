# E107 research contract — isolated labeled noun/verb probes

**User direction:** Instead of further spelling correction, use a small `word,label` list of words already recognized. Label NOUN or VERB. Keep existing learned weights frozen. Determine whether labels transfer to words without those labels.

- No official Academy gate changed. Experiment is stacked upon the frozen E106 surrogate, whose source checkpoints were actually restored from the previously generated ZIP; original E105 checkpoints are not available.
- Input 36 curated single-word labels; 18 labeled examples per run. No new sentences, definitions, word meaning, or third-party pretrained model.
- For every run, use word-type-disjoint POS teaching, development, and exam word sets; verify no exam word gets a POS label in training. Also evaluate held-out words not known to E106 at all.
- Quantify memorization vs transfer. Compare identical-label-budget trained head over random frozen word representations, and spelling-similarity lookup.
- Check exact old weights before/after training and that older word recognition outputs are unchanged. Never promote a failed checkpoint.
- Save six isolated heads, all wrong predictions, per-run train+exam metrics, split records and source hashes; execute local tests.

**Verdict:** See `E107_REPORT.md`. Generalization not demonstrated. Any future advancement requires a *new*, preregistered independent test, including context-dependent role ambiguity.