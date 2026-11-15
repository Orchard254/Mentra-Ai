# Mentra Academy English Transfer and Correction Batch 03 v0.4.0

**Original educational data candidate; not a KICD publication, not a trained model, not a sealed exam.** Created 2026-11-15.

Adds 40 independent original TRAIN documents (16 explicit grammar lessons and 24 varied reading passages), 12 independent DEVELOPMENT passages and 12 separate illustrative teacher corrections. The source of external curriculum guidance is **KICD only**, specifically its 2024 Grade 1-3 English Language Activities design. No KICD document text, publisher coursebook, or OER passage was reproduced. No model training happened during preparation.

## Data loading
`corpus.jsonl` follows the native V2 `src/mentra/data/documents.py` schema: id, text, sha256, approved, license, consent, family, template_family, version, storage_location, native stage and split. Canonical TRAIN and DEVELOPMENT records are in one file with unambiguous split values. Each has independently authored text; do not accidentally train on development records.

`practice_corrections.jsonl` is a **separate teaching index, not the canonical next-token corpus**. Its incorrect answers are *invented examples of possible learner errors*, not logged failures of Mentra. They must not be described as results of an examination. Use this file only after designing explicit question/answer/explanation supervision and an unseen retest.

## Rights and limitations
The owner directed preparation and project training of original authored Mentra content. This owner-authorization receipt does not grant a public CC0/CC-BY license or reproduction rights to KICD source documents. The KICD revised 2024 design expressly reserves rights; consult its topics, but do not ingest its PDF text. KICD OER terms prohibit commercial use; no OER resource was imported.

Current tests verify record IDs, original text hash checks, source split isolation by unique families, canonical fields and within-batch 12-word train/development overlap. Editorial content was author-reviewed only, not independently teacher certified. Dataset scale is insufficient for broad language-model competence. **Cross-batch leakage with #153/#157/#158 has not yet been fully audited**; do not silently concatenate them.

Do not refit the frozen 4096-tokenizer or restart the accepted V2 student. Preserve V1/F1 evidence, accepted weights, 15% replay, and held-out exams. No new neural checkpoint was made.

Curriculum source: https://kicd.ac.ke/wp-content/uploads/2024/10/Grade-1-3-English-Activities-Revised-Sept.pdf
