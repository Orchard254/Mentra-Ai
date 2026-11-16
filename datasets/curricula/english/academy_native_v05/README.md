# Mentra Academy â€” native V2 canonical dataset (v0.5.0)

Original Mentra-authored English curriculum data collected and transformed, **not KICD-publication content**, a sealed exam, a trained model or a proven language capability.

**216 documents: 184 TRAIN + 32 DEVELOPMENT**, taken once each from PRs #153, #157, #158, #159. Every source `text` is copied without alteration; its original claimed text SHA-256 is preserved in the field `sha256` and linked to an immutable source commit, file and line in `source_manifest.jsonl`. The source text hashes should be independently recomputed using `load_documents` (a regression test is included). The original source files remain unchanged. No extra copies from structured lesson views or worked-answer indexes were added.

The canonical training input is **only** `datasets/curricula/english/academy_native_v05/documents.jsonl`; never concatenate the previous PR JSONL files as additional training sources. Every row uses Sol's native `src/mentra/data/documents.py` schema (`license=owner-authorized`, `approved=true`, `consent`, `sha256`, `family`, `template_family`, `stage`, and `split`). `dev` is normalized to `development`; original grade/stage are retained separately and native stage mapping is explained by `stage_mapping_reason`. Proposed mapping does NOT certify mastery or exact KICD grade equivalence.

The original source batches record owner-approved publication but no downstream public reuse license. Owner's conversation instructions authorize creating and preparing **original project text for Mentra's own model training**; the `consent` receipt records only that limited use, not a blanket CC-BY/CC0 grant or third-party KICD permission. We have reproduced **zero KICD passages or OER excerpts**, using official KICD designs only for curriculum topic inspiration.

Author-side checks: 216 records, unique IDs and normalized full texts, complete required native fields, no family crossing train/development, no shared 12-token word sequences between splits. Stage mapping and semantic near-duplicate/educational quality require independent review. Run `pytest -q tests/unit/test_academy_native_corpus.py` and the full suite on a fresh checkout before merging. No GitHub-hosted CI success or model training is claimed.

Preserve Sol's frozen 4096-ID tokenizer, accepted same-weight checkpoint and 15% replay. Do not train on public DEVELOPMENT samples, any sealed examination, or Batch03's separate *illustrative* correction index. This file does not establish real error-driven learning; sealed exams must stay private.

## Native review correction (2026-11-15)

Two Batch 02 reading passages (`B02-READ-012`, `B02-READ-018`) discuss written
correspondence; the word "Letter(s)" in a title does not make them letter-identity
lessons. Their native stage is corrected to `stories`, with mapping reasons and
source-manifest entries updated. Exact teaching text, original grade/stage and
all source SHA-256 values remain unchanged. Corrected TRAIN counts: 9 letters,
91 sentences, 52 stories, 32 paragraphs (184 total). DEV remains 32 documents.

Native validation recomputed all 216 hashes and compared every text with its
immutable original Git source record. The frozen tokenizer round-trips every
record: 56,673 encoded tokens for 141,916 UTF-8 bytes (median 198.5 tokens per
record; max 612). 178 records exceed 128 tokens; none exceeds the model's 1024
context, so use document-isolated windows rather than truncating whole lessons.
These measurements do not refit the tokenizer. Its long-token overfitting
limitation remains; family labels/12-word checks are structural diagnostics,
not independent semantic or educator certification. See research/academy-data-review.
