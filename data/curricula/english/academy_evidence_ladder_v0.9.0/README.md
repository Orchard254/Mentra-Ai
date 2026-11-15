# Mentra Academy — Evidence Ladder v0.9.0 (TRAIN-only candidate)

The purpose of this original dataset is to establish a *later* progression from recognizing printed words to retrieving a fact from a sentence, ordering events, and distinguishing supported answers from absent information. It is intentionally separate from Sol's preregistered E-BLANK-001 study (PR #175) and must **NOT** enter its training arms after preregistration.

## Scope

- **32 independent original sources**, 40 TRAIN-only exercises.
- **P0 (8):** Identify/copy a precise printed word. This does not prove generalized reading ability.
- **P1 (8):** Answer directly from one sentence with an auditable evidence span.
- **P2 (8):** Follow the order of two or three explicitly described events.
- **P3 (16):** Eight two-question **contrastive pairs** from the same source passage: one answer explicitly supported by the passage and one requiring the exact answer `not stated`. Balanced eight supported/eight unsupported. For supported questions, the cited answer occurs in the first sentence for four examples and in the second sentence for four examples, reducing a fixed-position shortcut. This teaches *calibrated answerability*, not an actual verified ability to reason.
- Both questions within a P3 pair carry the same `source_id` and `source_sha256`; do not split them across TRAIN/DEV or treat them as independent holdout samples.

## Files

`sources.jsonl` holds every original text exactly once, with content hash and source identity. `train_exercises.jsonl` holds the task text, explicit prompt and answer, source ID/hash, prerequisite tiers, literal evidence span (or null), `answerable`, `teacher_explanation` and training/authorization status. `author_validation.json` gives the metadata and lexical collision receipt. `tests/unit/test_academy_evidence_ladder_data.py` checks core invariants.

**Important**: this is **not** `mentra.data.documents` canonical prose, and has not been ingested or trained. A supervised adapter must explicitly train only `correct_answer` after a validated prompt. `teacher_explanation` is teacher-side metadata, not Mentra's response or neural evidence. All records have `approved_for_training:false` until educational and experiment review. No native model/weights/tokenizer or prior source changed.

## Quality and research limits

All source texts and questions were freshly authored for Mentra, with no copied KICD, textbook or third-party passages. No school-grade or Academy mastery claim. Author-side checks verified all source SHA-256 receipts, all known answers as literal substrings of an evidence span inside the referenced source, exactly eight balanced P3 pairs, unique normalized sources/prompts, and **no shared 12-word spans** against 284 existing/proposed Academy documents (merged #160 + draft #161/#165/#176). The 12-word check is not meaningful for short single-sentence sources, so it does **not** certify absence of semantic overlap. Exact prompts were also compared against PR #168/#169/#173 and the public ARTICLES-001 exam.

A source lacking an answer does not prove the model can recognize missing evidence: require independent *fresh* protected unseen examples of unknown/answerable cases, with source-family separation. Do not teach on DEV/exam questions. No protected exam is published in this PR, and no student responses or weight updates are claimed. Educational review and clean Python tests remain outstanding.

Grade labels are intentionally omitted; P0–P3 describe **proposed prerequisite capabilities**, not Kenyan school grade levels.
