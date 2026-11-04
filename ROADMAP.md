# Mentra incremental roadmap

## V0.1 — execution foundation

- [x] Own initialized decoder-only Transformer
- [x] UTF-8 tokenizer, training script, generation script
- [x] Checkpoint writer and smoke tests
- [ ] Validate with a meaningful held-out text dataset
- [ ] Record learning curves and reproducibility settings

## V0.2 — language learning

- [ ] Curated, licensed foundational text corpus
- [ ] Fixed train/validation/test splits and baseline evaluation
- [ ] Small-scale fluency and held-out loss benchmark

## V0.3 — teacher introduction

- [ ] Teacher interface, permission/license review, cost limits
- [ ] Task creation, answer checking and traceable learning records
- [ ] Independent evaluation separate from teacher lessons

## V0.4 — targeted improvement

- [ ] Deficiency diagnosis and targeted example selection
- [ ] Compare against a fixed-data learner with matched compute
- [ ] Test generalization, retention and regression after each update

## Graduation rule

A capability is marked *provisionally learned* only after independent held-out testing. Subsequent checkpoints must preserve previous skills or explicitly record a regression.
