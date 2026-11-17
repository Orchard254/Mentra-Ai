# KICD G2 English Language Activities Curriculum — Mentra Dataset

## Source Reference

Kenya Institute of Curriculum Development (KICD) Primary/Pre-Primary Curriculum Designs:
- KICD CBC Materials page: <https://kicd.ac.ke/cbc-materials/>

**Curriculum direction only**: No KICD lesson text, exercises, or tables are copied into these files. Materials are original Mentra-authored content aligned to the KICD competency framework.

## Folder Structure

```
kicd_g2_english_language_activities_v1.0.0/
├── dataset_summary.json
├── README.md
├── listening_speaking/
├── reading/
├── language_use/
├── writing/
```

## G2 Strands & Sub-strands (from KICD Curriculum Design)

### Listening Speaking

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 1.1 | Pronunciation and vocabulary (blends, digraphs) | 60 | All themes |

### Reading

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 2.1 | Fluency (speed, expression, accuracy) | 20 | All themes |
| 2.2 | Comprehension (predictions, inference, details) | 15 | All themes |

### Language Use

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 3.1 | Verbs (to be, to do, to have) | 20 | All themes |
| 3.2 | Pronouns (subjective, objective) | 10 | All themes |
| 3.3 | Singular/Plural nouns | 15 | All themes |
| 3.4 | Sentences (simple, compound) | 10 | All themes |
| 3.5 | Tenses (present, past) | 10 | All themes |

### Writing

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 4.1 | Handwriting (legibility, descenders) | 10 | All themes |
| 4.2 | Spelling (patterns, blends, rules) | 15 | All themes |
| 4.3 | Punctuation (capitalization, full stops, question marks) | 10 | All themes |
| 4.4 | Guided Writing (sentences, short paragraphs) | 15 | All themes |

**Total G2 lessons: ~210** across 4 strands, 12 sub-strands

## Schema Compliance

All records follow `src/mentra/data/documents.py` schema (Mentra V2):
```json
{
  "id": "kicd-pp1-greetings-and-farewell-1-1-1-001",
  "text": "Teacher: Good morning, class. Students: Good morning, teacher. [Lesson 1 of 3]",
  "split": "train",
  "sha256": "content hash",
  "license": "owner-authorized",
  "approved": true,
  "consent": "owner authorization statement",
  "language": "en",
  "stage": "letters|sentences|stories|paragraphs",
  "family": "kicd_english_language:pp1_greetings_and_farewell_1_1_1_L001",
  "template_family": "kicd_english_language:template:pp1_greetings_and_farewell_1_1_1_L001",
  "version": "1.0.0",
  "storage_location": "datasets/curricula/english/kicd_pp1_english_language_activities_v1.0.0/...",
  "provenance": "original_synthetic_mentra_educational_text_2026-11-17",
  "source_batch": "kicd_aligned_v1.0.0",
  "educational_level": "PP1|PP2|G1|G2|G3",
  "theme": "Theme Name",
  "sub_strand": "1.1.1",
  "kicd_strand": "listening_speaking|reading|language_use|writing"
}
```

**KICD Strand → Mentra Stage Mapping:**
- `listening_speaking` → `sentences` (oral language)
- `reading` → `letters` (pre-reading, letter recognition, phonics, fluency, comprehension)
- `language_use` → `sentences` (grammar, syntax, sentence structure)
- `writing` → `letters` (letter formation, handwriting, spelling, punctuation, composition)

## Status

**Staged for review** — not train-authorized. Each lesson requires explicit owner authorization before training. Do not combine folders as training data; select one sub-strand at a time.

## Provenance

Created 2026-11-17. Original Mentra-authored content aligned to KICD English Language Activities competency framework. Historical `storage_location` and `source_file` fields in records reference this folder path.
