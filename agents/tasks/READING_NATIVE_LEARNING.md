# M001-R3 — Native reading rehearsal bridge: protocol frozen before run

2026-11-15. This is a bounded **integration and learning smoke test**, not a new E-series experiment, not certification of reading comprehension, and **not continuation of the accepted F1 Academy student**. It implements the owner's distinction between programmed reading and actual weight updates.

## Primary question
Can the *existing canonical native MentraLM*, starting from a declared scratch initialization, update its own trainable weights through a self-supervised exercise extracted mechanically from the *actual M001 observation database*? Does the resulting candidate reduce heldout source-level missing-word loss compared with its identical never-trained initialization? Report heldout exact-answer rate, majority-word baseline and whether the compact temporary notes actually add predictive value.

## Design frozen before any model training
- Reuse exact immutable `src/mentra/modeling/transformer.py` and `src/mentra/tokenization/byte.py` from the accepted repository. No pretrained external model, no teacher API, no hand-written answers or relation IDs are given to the optimizer.
- SQLite reader: explicit `train_sources` and `val_sources` with no overlap; **also reject identical document hashes and identical raw sentences across splits**; verify the original document SHA256 and exact observation spans; open DB in read-only mode. Skip sentences without a content word after the first 4 words, without an adequate context, or whose target word occurs elsewhere in the prompt. Every target is recovered by temporarily masking a word in the raw observation; **this is programmed exercise creation, not model-learned tokenization**.
- At training: note-first temporary 4-token memory text plus original sentence with the last eligible distinctive word masked. The target answer is that masked word. Optimize *answer-only native byte causal-loss* with AdamW, not retrieval from SQL during the learning step. No source truth labels.
- Expose `mentra reading-train` only with `--research-only`. Require an empty destination, explicit disjoint sources, train/val sizes >=8/4. Initialize a **separate scratch-only candidate**, never load or rewrite F1, F2 or accepted Academy checkpoints. No implicit promotion. Output candidate tensor state, source SHA manifest, initial/final native weight digests, metrics and demonstration predictions.
- Default local smoke training config: 1 native Transformer block, 48 hidden, 4 heads, context 128 bytes, LR .002, seed 17, 120 gradient steps, batch 16, PyTorch CPU threads 1; no hyperparameter edits after looking at results. Small GPU-free budget.
- Evaluation frozen to val sources not used for gradients, 20 paired prompts maximum for exact-response decoding. Measure (a) mean answer-only cross-entropy before update and after, (b) accuracy before/after, (c) majority-answer baseline, and (d) trained model with original notes vs same prompt with note replaced by `[unknown]`. A loss decrease from previous random initialization is weight-dependent learning of a **limited text completion task**, not understanding, source truth, or a semantic inference mechanism. If note ablation does not hurt, report that notes were *not shown to contribute*.

## Acceptance criteria
- Local deterministic unit tests with **real** `MentraLM.forward`/autograd and proof weight SHA changes.
- Rejected non-disjoint sources and tampered source records, no overwritten output folders, no hidden checkpoint restoration, and no writes to the observation ledger.
- Heldout val loss strictly lower than unchanged initialization for 2 preselected synthetic seeds **only if** result is actually measured. Fail qualifies as a negative outcome. No later tuning to boost metrics.
- Untrained and majority baselines reported, not omitted. Limited output treated as developmental evidence only.
- Preserve complete local logs; **no trained weights committed to Git**; Git branch only carries code/tests/report, no accepted checkpoint updates.

## Release gate
The M001-R0/R1/R2 branches remain draft, and G00 `main` protection, full installed-package tests and independent review remain unverified. Actions credits are exhausted; honest isolated native tests do not substitute for full-repo verification. Reading rehearsal must stay research-only until F1 accepted parent is available in a trusted runtime and F1 retention is rechecked.
