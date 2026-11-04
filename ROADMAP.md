# Mentra incremental roadmap

## V0.1 — Foundation (completed)
- [x] Initialized decoder-only Transformer, byte-level tokenizer, training and saved weights.
- [x] Local generation and smoke tests.

## V0.2 — Controlled language generation (demonstrated)
- [x] Deterministic sentence generator and separate train/validation/test sentences.
- [x] Data manifest, validation-selected checkpoint and held-out test.
- [x] Recognizable short sentences under restricted grammar.
- [ ] Larger, appropriately licensed corpus and fluency assessment.

## V0.3 — Bounded Teacher–Student learning (demonstrated)
- [x] Teacher planning protocol and deterministic local diagnostic teacher.
- [x] Optional Chat Completions-compatible teacher (unit tested, **not live-tested**).
- [x] Two question-answering skills with disjoint sentence splits.
- [x] Answer-only supervision, targeted lessons, QA and language rehearsal.
- [x] Checkpoint regression gates and validation-driven teaching decisions.
- [x] Held-out test run only after checkpoint selection.
- [ ] Live LLM teaching with approved provider, budget and usage terms.

## V0.4 — Scientific comparison (next)
- [ ] Compare adaptive teacher against fixed balanced curriculum at equal compute.
- [ ] Evaluate unfamiliar sentence formats, not only unseen template combinations.
- [ ] Freeze independent retention tests for language and QA across checkpoints.
- [ ] Expand curriculum only when narrow results hold up.

## Graduation rule

A skill is provisional until independent tests support transfer. Never hide regressions: preserve previous weights and evaluate new versions before promotion. Keep costs small and experiments reproducible.
