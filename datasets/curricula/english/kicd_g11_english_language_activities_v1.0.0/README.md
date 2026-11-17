# KICD G11 English Language Activities Curriculum — Mentra Dataset

## Source Reference

Kenya Institute of Curriculum Development (KICD) Senior School Curriculum Design — Grade G11 English.

- KICD CBC Materials page: <https://kicd.ac.ke/cbc-materials/>

**Curriculum direction only**: No KICD lesson text, exercises, or tables are copied into these files. Materials are original Mentra-authored content aligned to the KICD competency framework and generated from encoded teaching procedures.

## Folder Structure

```
kicd_g11_english_language_activities_v1.0.0/
├── dataset_summary.json
├── README.md
├── listening_speaking/
├── reading/
├── language_use/
├── writing/
```

## G11 Strands & Sub-strands (from KICD Curriculum Design)


### Listening and Speaking

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 1.1 | Critical Listening and Analysis | 5 | General |
| 1.2 | Speaking Fluency and Expression (advanced) | 5 | General |
| 1.3 | Pronunciation and Prosodic Control (mastery) | 5 | General |

### Reading

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 2.1 | Intensive reading (critical analysis) | 5 | General |
| 2.2 | Extensive reading (independent research) | 5 | General |
| 2.3 | Fluency and comprehension (mastery) | 5 | General |

### Language Use

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 3.1 | Grammar in Context (advanced syntax) | 5 | General |
| 3.2 | Advanced Verb Systems | 5 | General |
| 3.3 | Cohesion and Coherence (discourse grammar) | 5 | General |

### Writing

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 4.1 | Academic Writing (research and argument) | 5 | General |
| 4.2 | Professional and Technical Writing | 5 | General |
| 4.3 | Literary Analysis and Creative Writing (advanced) | 5 | General |
| 4.4 | Writing for Digital and Multimodal Contexts | 5 | General |

**Total G11 lessons: ~65** across 4 strands, 13 sub-strands.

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
