# KICD G12 English Language Activities Curriculum — Mentra Dataset

## Source Reference

Kenya Institute of Curriculum Development (KICD) Senior School Curriculum Design — Grade G12 English.

- KICD CBC Materials page: <https://kicd.ac.ke/cbc-materials/>

**Curriculum direction only**: No KICD lesson text, exercises, or tables are copied into these files. Materials are original Mentra-authored content aligned to the KICD competency framework and generated from encoded teaching procedures.

## Folder Structure

```
kicd_g12_english_language_activities_v1.0.0/
├── dataset_summary.json
├── README.md
├── listening_speaking/
├── reading/
├── language_use/
├── writing/
```

## G12 Strands & Sub-strands (from KICD Curriculum Design)


### Listening and Speaking

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 1.1 | Critical Discourse Analysis | 5 | General |
| 1.2 | Public Speaking and Persuasion (mastery) | 5 | General |
| 1.3 | Phonology and Prosody (expert) | 5 | General |

### Reading

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 2.1 | Advanced Literary Theory and Criticism | 5 | General |
| 2.2 | Independent Research and Scholarship | 5 | General |
| 2.3 | Reading Fluency and Critical Engagement (mastery) | 5 | General |

### Language Use

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 3.1 | Grammar as Choice: Discourse and Register | 5 | General |
| 3.2 | Advanced Syntax and Stylistics | 5 | General |
| 3.3 | Language Variation and Change | 5 | General |

### Writing

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 4.1 | Scholarly Writing and Publication | 5 | General |
| 4.2 | Professional Writing Portfolio | 5 | General |
| 4.3 | Creative Writing: Manuscript Development | 5 | General |
| 4.4 | Digital Humanities and Computational Writing | 5 | General |

**Total G12 lessons: ~65** across 4 strands, 13 sub-strands.

## Schema Compliance

All records follow `src/mentra/data/documents.py` schema (Mentra V2): required provenance fields, approved rights, content SHA-256, stage/split validity, unique IDs and normalized text, and no family/template leakage across splits. This dataset passes `validate_documents`.

**KICD Strand → Mentra Stage Mapping:**

- `listening_speaking` → `sentences` (oral language)
- `reading` → `letters` (pre-reading, fluency, comprehension)
- `language_use` → `sentences` (grammar, syntax, sentence structure)
- `writing` → `letters` (spelling, punctuation, composition)

## Status

**Staged for review — not train-authorized.** Dataset acceptance in Mentra is a per-lesson model gate (held-out examination + prior-skill retention + ledger checkpoint), not a property of a dataset folder. No dataset in this repository is "validated learning data." Each lesson requires explicit owner authorization before training. Do not combine folders as training data; select one lesson at a time.

## Provenance

Created 2026-11-17. Original Mentra-authored content generated from encoded KICD-aligned teaching procedures. No KICD text copied; curriculum direction only.
