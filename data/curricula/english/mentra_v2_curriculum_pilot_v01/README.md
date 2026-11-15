# Mentra V2 — English Curriculum Pilot v0.1.0

This is a **usable, newly authored pilot teaching dataset** for Sol's V2 dataset loader and curriculum tests. It is NOT enough to pretrain a capable 12M-parameter language model. No model training was done while producing these files.

## Core learning philosophy
We **teach grammatical rules as educational content**, including `SUBJECT + VERB + OBJECT`, and pair each explanation with varied examples and guided worked answers. We do **not** implement grammatical parsing rules that predetermine Mentra's neural answer. The native Transformer should acquire patterns through next-token prediction on the lesson text and independent continuous prose.

The SVO pattern is **one common English structure**, not a universal definition; the lesson on complete subject–verb sentences without an object follows it.

## Contents
- `train/lm_documents.jsonl`: canonical training documents. Each line is one independent document with ID, unit, stage, kind, text, provenance and SHA-256.
- `train/lessons.jsonl`, `readings.jsonl`, `dialogues.jsonl`: structured teaching and prose views of those SAME documents, not extra training copies.
- `train/guided_practice.jsonl`: worked question-answer records useful for later guided teaching; all are already present in lesson text and must not be double-counted accidentally.
- `dev/`: separate, fully novel development source documents with equivalent schema. NEVER fit the tokenizer or run gradient updates on these.
- `*/corpus_preview.txt`: human-readable preview only. It concatenates documents for inspection; **train from JSONL records**, adding BOS/EOS/DOCSEP and document masking correctly as defined in the selected tokenizer/trainer.
- `manifest.json`: provenance, counts, curriculum map and limitations.
- `metadata/sha256_manifest.json`: SHA-256 over all other files at packaging time.

## Sol integration steps
1. Check issue `#143` (final design contract), dataset issue `#145`, and this data card before any data ingestion.
2. Verify each source's `source_sha256 == sha256(text.encode('utf-8'))`. Verify package hashes against `metadata/sha256_manifest.json`.
3. Fit the frozen **4096-ID byte-level BPE tokenizer on `train` only**. Never mix in `dev` content for vocabulary fitting.
4. Construct autoregressive batches from `lm_documents.jsonl` using each `text`; keep document boundaries and ignore PAD loss. Initial no-cross-document packing.
5. Use stage weights or a curriculum schedule over S0–S3. **Do not train every stage from scratch.** If V2 weight and tokenizer lineage are initialized, continue with the same student.
6. Use `dev` for development diagnostics and held-out next-token loss only; it is not a sealed exam, and no qualification claim can use this as the protected independent benchmark.
7. Expand this pilot substantially with diversified high-quality licensed text and original stories before meaningful full-model pretraining. Preserve source/version IDs and licenses.

## Copyright/privacy and limitations
Every passage was newly drafted for this project, not copied from a public book or sourced from a website. This is AI-generated material; **the owner approved publication to the public Mentra-Ai GitHub repository on 2026-11-15**. An explicit reuse license has not yet been selected; do not assume CC0/CC BY or unrestricted redistribution. Editorial/educational suitability remains to be independently reviewed. The content contains fictional names and everyday examples rather than user/private records.

The pilot focuses on English. It does not teach spoken phonetics or visual grounding. It is NOT a sealed benchmark, not a source of truth for all grammar, and not evidence that the neural model has learned. Answers in lesson text are teacher examples, not Python inference-time rules. Some examples allow more than one correct answer; the provided answer is one acceptable guided response.

See `PUBLICATION_NOTICE.md` for the publication terms and current review status.
