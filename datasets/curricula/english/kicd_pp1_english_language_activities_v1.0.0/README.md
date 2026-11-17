# KICD PP1 English Language Activities Curriculum — Mentra Dataset

## Source Reference

Kenya Institute of Curriculum Development (KICD) Primary/Pre-Primary Curriculum Designs:
- KICD CBC Materials page: <https://kicd.ac.ke/cbc-materials/>

**Curriculum direction only**: No KICD lesson text, exercises, or tables are copied into these files. Materials are original Mentra-authored content aligned to the KICD competency framework.

## Folder Structure

```
kicd_pp1_english_language_activities_v1.0.0/
├── dataset_summary.json
├── README.md
├── listening_speaking/
├── reading/
├── writing/
```

## PP1 Strands & Sub-strands (from KICD Curriculum Design)

### Listening Speaking

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 1.1.1 | Greetings and farewell | 3 | Greetings and Farewell |
| 1.1.2 | Time-related greetings and farewell | 3 | Greetings and Farewell |
| 2.1.1 | Self awareness | 2 | Myself |
| 2.1.2 | Listening for enjoyment | 3 | Myself |
| 3.1.1 | Family members | 2 | My Family |
| 3.1.2 | Talking about family | 2 | My Family |
| 4.1.1 | Home vocabulary | 3 | My Home |
| 4.1.2 | Describing home activities | 2 | My Home |
| 5.1.1 | Neighbourhood sounds | 2 | My Neighbourhood |
| 5.1.2 | Community helpers | 2 | My Neighbourhood |
| 6.1.1 | School routines | 3 | My School |
| 6.1.2 | Classroom language | 2 | My School |

### Reading

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 1.2.1 | Reading readiness | 4 | Greetings and Farewell |
| 2.2.1 | Book handling | 2 | Myself |
| 2.2.2 | Reading posture | 2 | Myself |
| 3.2.1 | Picture reading | 3 | My Family |
| 4.2.1 | Environmental print | 2 | My Home |
| 5.2.1 | Sign reading | 2 | My Neighbourhood |
| 6.2.1 | Classroom labels | 2 | My School |

### Writing

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 1.3.1 | Print awareness | 2 | Greetings and Farewell |
| 2.3.1 | Scribbling and drawing | 3 | Myself |
| 3.3.1 | Scribbling and drawing family | 3 | My Family |
| 4.3.1 | Pattern writing | 3 | My Home |
| 5.3.1 | Tracing shapes | 2 | My Neighbourhood |
| 6.3.1 | Name writing | 3 | My School |

**Total PP1 lessons: ~62** across 3 strands, 25 sub-strands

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
