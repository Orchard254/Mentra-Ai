# Preregistered dataset — Productive Word Formation V1 (2026-11-30)

**Status:** dataset design and construction authorized by owner. **No training run is authorized.**
This is V1 objective 2 (language modeling) and the first controlled language-learning dataset.

> **Revision 2 — review corrections (2026-11-30).** The first draft was retained but corrected:
> roots with irregular `-er` forms (`cook`, `sail`, `milk`) were removed; tautologies such as
> "to teach means to teach" were replaced with explicit meanings; `-s`/`-es` agreement was fixed
> (`teach → teaches`, `watch → watches`); and direct generation rows were added, where the answer
> is the derived word itself rather than `yes`/`no`. A real token-emission audit now records which
> derived-word token IDs were ever targets in the accepted student's TRAIN receipts.

## Capability

English derivational morphology with the agent suffix `-er`: `teach → teacher`, a person who teaches.
The student must learn the root, the suffix contribution, the change in meaning and the grammatical
role — then apply the pattern to roots it was not taught.

## Four training components

| Component | Teaches | Example format |
|---|---|---|
| Root learning | Root meaning and grammatical role | `A teacher teaches. Teach is a doing word.` |
| Word formation | Components combine into a new word | `teach + er becomes teacher.` |
| Contextual usage | The new word in a sentence | `The teacher is a person. The teacher teaches.` |
| Contrastive | When the suffix is right or wrong | `A painter paints. A paint is not a painter.` |

Phrasings are varied across at least six templates per component; no single template dominates.

## Splits and leakage rules

- **TRAIN roots:** a fixed set of roots used in all four components.
- **DEVELOPMENT roots:** disjoint roots, same templates; used for lesson selection only.
- **HELDOUT roots:** disjoint real English roots (`build`, `explore`, `design`) for transfer exams.
- **INVENTED roots:** disjoint invented strings for rule transfer beyond familiar vocabulary.
- Root strings never cross splits. A normalized-text dedupe runs across all rows.
- Family and template_family never cross splits (required by `src/mentra/data/documents.py:45-49`).

## Token-emission constraint — measured gate

The accepted 4,096-ID byte BPE tokenizes target words into merge IDs. Several taught words are
**single merge tokens never emitted in training** (`teacher` → `2191`, `painter` → …390,
`designer` → …3637); earlier work showed the output head cannot emit never-trained token IDs
(`research/COPY_SCRATCH_RESULT.md:14,36`; `research/VOCAB_GENERALIZATION_MAP.md:30`).

Therefore every required answer string in the dataset must satisfy:

1. it round-trips through the frozen tokenizer; and
2. its token IDs are present in TRAIN answer positions (a recorded exact set), or the item is marked
   `REQUIRES_NEW_OUTPUT_TOKEN` and cannot be used as a pass gate.

If held answers require unseen merge IDs, the exam must score them with a **trained-token paraphrase**
(e.g. `yes/no` to "is a builder a person who builds?") rather than demanding emission of `builder`.

**Measured audit (`scripts/word_formation_audit.py`):** 249 token IDs ever appeared as answer targets
in accepted TRAIN receipts. Of the derived words, only `teacher.` and `writer.` have every answer
token already seen; `explorer.`, `designer.`, `builder.` and all invented forms contain at least one
never-emitted ID (commonly `2775`). Therefore the sealed exam uses trained-token comprehension and
selection for the three heldout real roots; direct generation rows for them remain only in TRAIN
and DEVELOPMENT. Invented roots additionally receive sealed direct-generation rows as a diagnostic
of unseen-root construction; because their answer IDs were never emitted by the parent, these rows
are reported but do not serve as the mastery gate. No productive generation claim is made before
training. The audit execution output is preserved in `research/WORD_FORMATION_EMISSION_AUDIT.json`.

**Final correction — generation leakage.** Generation prompts were rewritten so the derived word
never appears in the input, e.g. `Root: teach / Suffix: -er / Meaning of suffix: a person who
performs the action / Construct the resulting word.` → `teacher`. A test rejects any generation row
whose target appears in its prompt. Meaning phrases use explicit checked gerund forms per root
(`design → planning how something will look or work`; `farm → growing crops or raising animals`),
so every generated sentence is grammatical. Training remains unauthorized pending owner approval.

## Evaluation — separate measurements

| Measurement | Method | Fixed bar |
|---|---|---|
| Word formation | Emit or select the withheld `-er` form | ≥0.90 |
| Interpretation | Answer whether the new word means "person who <root>s" | ≥0.90 |
| Grammatical usage | Answer whether the word names a person | ≥0.90 |
| Generalization | Same on heldout real roots and invented roots | ≥0.90 each |
| Retention | Nine accepted skills after any later training | ≥0.95 each |

A model reproducing only TRAIN pairs must fail: heldout and invented roots are disjoint from TRAIN.

## Boundaries

- No tokenizer replacement, model expansion or accepted-checkpoint change.
- No training. This document authorizes dataset construction and read-only token checks only.
- If the emission gate forces paraphrase scoring, that limitation is recorded, not hidden.
