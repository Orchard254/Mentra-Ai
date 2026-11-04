# Mentra incremental roadmap

## V0.1 — Foundation (completed)

- [x] Original initialized decoder-only Transformer.
- [x] Byte-level tokenizer, training, local generation and saved weights.
- [x] Smoke tests.

## V0.2 — Controlled language generation (demonstrated)

- [x] Deterministic original sentence generator with separate whole-sentence train/validation/test splits.
- [x] Manifest hashes and reproducible run parameters.
- [x] Validation metric, best checkpoint and final held-out test.
- [x] Recognizable English sentences from the student (narrow synthetic grammar).
- [ ] Larger, appropriately licensed natural-language corpus and fluency evaluation.
- [ ] Matched-compute fixed-data baseline.

## V0.3 — Teacher introduction (not implemented)

- [ ] Teacher model interface and training-use/terms review.
- [ ] Teacher-generated targeted lessons for one measured weakness.
- [ ] Independent verification and learning-progress records.
- [ ] Budget and data-leakage safeguards.

## V0.4 — Targeted improvement (not implemented)

- [ ] Targeted retraining selected by failure diagnosis.
- [ ] Frozen benchmarks and backward-retention tests.
- [ ] Equal-compute baselines comparing adaptive and fixed curricula.

## Graduation rule

A capability is provisional until supported by tests on unfamiliar examples. Never hide regressions: save the previous best weights and compare new versions before promotion.
