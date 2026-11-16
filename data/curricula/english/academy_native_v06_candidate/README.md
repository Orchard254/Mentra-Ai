# Academy native V2 corpus v0.6 candidate

This is a non-canonical, structurally validated union of the existing v0.5 native corpus and the separately authored Batch 04, 05, and 06 source packages. Source text/metadata are copied unchanged. Do not treat this candidate as an accepted curriculum or proof of learner competence.

Validation results and source fingerprints are in `validation_report.json`. The frozen 4096-ID tokenizer was not refit or modified. All records round-trip through it; the new batches contain 53 TRAIN and 15 DEVELOPMENT records, and no new DEVELOPMENT source occurs in the tokenizer fit receipt. Cross-split families and exact normalized text are checked by the native loader; shared 12-word TRAIN/DEVELOPMENT phrase overlap is zero.

The `letters` root subset contains 17 TRAIN and 3 DEVELOPMENT documents. This is larger than the previous 9/1 subset but still a small public development sample. Structural validation is not semantic/educator review. This candidate is not canonical; no Academy mastery or independent semantic quality is claimed.
