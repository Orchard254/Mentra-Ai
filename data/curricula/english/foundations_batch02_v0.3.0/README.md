# Mentra V2 — Foundational English Batch 02 (v0.3.0)

**Status:** Original, author-reviewed teaching dataset, prepared 2026-11-15 for public review and integration. **This is NOT an official KICD publication, not KICD-endorsed, not an accepted neural checkpoint, and not sufficient alone to train a capable language model.** Public display authorized by project owner; no downstream open-source dataset license has been selected.

## What this batch completes

Batch 01's [52-item proposed foundational objectives](../foundations_batch01_v0.2.0/curriculum/foundational_inventory.jsonl) had 15 full lesson examples and **37 gaps**. This batch contains one original full lesson for **every 37 remaining objectives**. The `curriculum/coverage_delta.jsonl` records the 15 previously covered objectives and the 37 new lesson IDs, establishing **52/52 planned objective coverage by published lesson drafts across Batch 01 + Batch 02**. Coverage is a content-inventory count, **not certification of competence, volume, or KICD exact outcomes**.

## Content summary

- `37` original explanatory lessons, each with five varied examples, a boundary/exception note, a short reading passage, three worked questions/answers and an independent practice prompt.
- `20` additional independently authored connected reading passages across PP2 through Grade 3, with one accompanying answerable reading question each in a **separate index**, not duplicated language-model text.
- `10` original multi-turn dialogues for language in context.
- `111` worked question-answer entries **already included** in those lessons; and `20` reading-comprehension question-answer records in a separate indexed view. Neither index should be indiscriminately concatenated to language-model text.
- `5` novel development-only documents and `10` public development questions. **No sealed graduation exam answers are included anywhere in this repository.**
- `67` canonical TRAIN documents containing 9,420 word tokens by simple regex counting. This is a small curriculum expansion, not frontier-scale text.

## Loading guidance for Sol

1. Train the V2 byte-level BPE tokenizer using ONLY `train/lm_documents.jsonl` and earlier approved **TRAIN** records. Keep `dev/` and future sealed exams entirely outside tokenizer fitting and gradient updates.
2. Train autoregressive language modeling on each canonical `text`. Store document boundaries and never pack unrelated document tokens into attention without the appropriate mask.
3. The structured lesson and answer index are alternative views of the same training text. **Never concatenate them all blindly**—that would present the same exercises multiple times while falsely increasing corpus size.
4. Teach grammatical rules in the prose examples (e.g., agreement and the **common but non-universal** Subject + Verb + Object pattern), not by shipping a Python answer engine as neural grammar.
5. Use curriculum `objective_id` for lesson selection and progression metadata only, not as proof that the native model has acquired the rule. New-lesson training continues the **same V2 weights** with transparent earlier-lesson replay and retention checks.
6. The five `dev` passages are development diagnostics. Graduation requires independently protected, withheld skill exams built outside the public repository and scored after appropriate teaching exposure.
7. Keep V1 accepted F1 and prior experiment reports untouched. This batch contains **data only**, not model code or checkpoint changes.

## Rights, authenticity and limitations

KICD's public curriculum index (https://kicd.ac.ke/cbc-materials/) informed the broad ordering of levels. **All explanations, examples, reading passages, questions and answers in this batch are independently newly written**; no bulk copying of KICD publication text. Grade alignment is an **independent Mentra Academy interpretation**, not a claim that every item maps exactly to a KICD strand/sub-strand. Early dialogue content is written text, and cannot demonstrate listening or spoken pronunciation without audio.

Publication in this repository was authorized by the owner; that does not automatically grant a public reuse license. See `CURRICULUM_SOURCES.md`, `EDITORIAL_REVIEW.md` and `metadata/quality_checks.json`. The previous draft PRs #153 and #157 are dependencies/history, not merged assumptions.
