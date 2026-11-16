# Mentra Academy Batch 05 (v0.7.0) — staging package

Original KICD-aligned contextual written-English sample pack: **12 TRAIN, 4 DEVELOPMENT** passages and **24 separate TRAIN-only guided questions**. This is not KICD-published content or an endorsed teaching course.

Official reference: https://kicd.ac.ke/wp-content/uploads/2024/10/Grade-1-3-English-Activities-Revised-Sept.pdf

KICD's revised 2024 early-years guidance recommends implicit written-language structures in Grades 1–3; formal grammar labels belong in later instruction. These passages avoid learner-facing formal grammar terminology. The entire content is newly authored for Mentra, not extracted from KICD designs or textbooks.

The documents are in native V2 loader format including original text SHA-256, stage, split, family, source and project-only owner consent. Do not merge Q&A as duplicate next-token training sources. The DEVELOPMENT passages are public diagnostics, not sealed graduation exams.

This source pack is published as a **candidate GitHub PR** and must pass the native Python loader tests on a fresh checkout before merging. There was no model training, no tokenizer refit, and no weight or accepted-checkpoint change. Source content should undergo cross-batch duplication/leakage and independent educator review before joining the unified canonical dataset.

## Cross-batch independent structural audit

At the pinned heads of PR #160 and #161, this batch plus 256 prior source records makes **272 proposed records (228 TRAIN, 44 DEVELOPMENT)**. There were **zero exact normalized text duplicates, zero duplicate IDs, zero cross-split family collisions and zero shared 12-word TRAIN/DEVELOPMENT phrases**. No pair was above 0.12 three-word-shingle Jaccard in a cross-split screen. This does not rule out paraphrase/semantic leakage, nor does it certify independent educational quality. The original trainer remains unchanged. **Do not ingest the three source collections twice**; an eventual accepted canonical union should be versioned and verified once.
