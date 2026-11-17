# KICD G10 English Language Activities Curriculum — Mentra Dataset

## Source Reference

Kenya Institute of Curriculum Development (KICD) Senior School Curriculum Design — Grade G10 English.

- KICD CBC Materials page: <https://kicd.ac.ke/cbc-materials/>

**Curriculum direction only**: No KICD lesson text, exercises, or tables are copied into these files. Materials are original Mentra-authored content aligned to the KICD competency framework and generated from encoded teaching procedures.

## Folder Structure

```
kicd_g10_english_language_activities_v1.0.0/
├── dataset_summary.json
├── README.md
├── listening_speaking/
├── reading/
├── language_use/
├── writing/
```

## G10 Strands & Sub-strands (from KICD Curriculum Design)


### Listening and Speaking

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 1.a | Extensive listening | 5 | General |
| 1.b | Etiquette | 5 | General |
| 1.c | Critical listening | 5 | General |
| 1.d | Pronunciation and conversational skills | 5 | General |
| 1.e | Intensive listening | 5 | General |
| 1.f | Non-verbal cues | 5 | General |
| 1.g | Selective listening | 5 | General |
| 1.h | Pronunciation and syllabic stress | 5 | General |
| 1.i | Interactive listening | 5 | General |
| 1.j | Pronunciation and conducting meetings | 5 | General |
| 1.k | Responsive listening | 5 | General |
| 1.l | Pronunciation and Emphatic Stress | 5 | General |
| 1.m | Intensive listening/Viewing | 5 | General |
| 1.p | Speaking fluency | 5 | General |
| 1.q | Selective listening | 5 | General |
| 1.r | Speaking fluency | 5 | General |

### Reading

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 2.a | Reading fluency | 5 | General |
| 2.b | Extensive reading | 5 | General |
| 2.c | Intensive reading | 5 | General |
| 2.d | Study skills | 5 | General |
| 2.e | Intensive reading | 5 | General |
| 2.f | Fluency | 5 | General |
| 2.g | Extensive reading (advanced) | 5 | General |
| 2.h | Extensive listening | 5 | General |
| 2.i | Critical reading | 5 | General |

### Language Use

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 3.a | Word classes | 5 | General |
| 3.b | Word classes (advanced application) | 5 | General |
| 3.c | Word classes (consolidation) | 5 | General |
| 3.d | Phrases | 5 | General |
| 3.e | Phrases (advanced) | 5 | General |
| 3.f | Clauses | 5 | General |
| 3.g | Clauses (advanced) | 5 | General |
| 3.h | Sentence structure | 5 | General |
| 3.i | Sentences | 5 | General |

### Writing

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 4.a | Sentence fluency | 5 | General |
| 4.b | Mechanics of writing: Spelling | 5 | General |
| 4.c | Elements of effective writing | 5 | General |
| 4.d | Mechanics of Writing: Punctuation | 5 | General |
| 4.e | The Writing Process | 5 | General |
| 4.f | Creative writing | 5 | General |
| 4.g | Functional writing | 5 | General |
| 4.h | Functional writing (advanced) | 5 | General |
| 4.i | Functional writing (consolidation) | 5 | General |

**Total G10 lessons: ~215** across 4 strands, 43 sub-strands.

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
