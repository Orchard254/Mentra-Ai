# KICD PP2 English Language Activities Curriculum — Mentra Dataset

## Source Reference

Kenya Institute of Curriculum Development (KICD) Primary/Pre-Primary Curriculum Designs:
- KICD CBC Materials page: <https://kicd.ac.ke/cbc-materials/>

**Curriculum direction only**: No KICD lesson text, exercises, or tables are copied into these files. Materials are original Mentra-authored content aligned to the KICD competency framework.

## Folder Structure

```
kicd_pp2_english_language_activities_v1.0.0/
├── dataset_summary.json
├── README.md
├── listening_speaking/
├── reading/
├── writing/
```

## PP2 Strands & Sub-strands (from KICD Curriculum Design)

### Listening Speaking

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 1.1.1 | Greetings and farewell | 3 | Greetings and Farewell |
| 1.1.2 | Time-related greetings and farewell | 2 | Greetings and Farewell |
| 2.1.1 | Listening for comprehension | 2 | Our Neighbourhood |
| 2.1.2 | News telling | 2 | Our Neighbourhood |
| 3.1.1 | Active Listening | 2 | Our School |
| 3.1.2 | Self-expression | 2 | Our School |
| 4.1.1 | Polite language | 2 | Our Market |
| 4.1.2 | Passing information | 2 | Our Market |
| 5.1.1 | Animal sounds | 2 | Animals |
| 5.1.2 | Describing animals | 2 | Animals |
| 6.1.1 | Weather vocabulary | 2 | Weather Conditions |
| 6.1.2 | Weather descriptions | 2 | Weather Conditions |
| 7.1.1 | Water sources | 2 | Water |
| 7.1.2 | Water uses | 2 | Water |
| 8.1.1 | Daily routines | 2 | Time |
| 8.1.2 | Days of the week | 2 | Time |
| 9.1.1 | Transport modes | 2 | Transport |
| 9.1.2 | Transport sounds | 2 | Transport |

### Reading

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 1.2.1 | Reading readiness | 3 | Greetings and Farewell |
| 2.2.1 | Book handling | 2 | Our Neighbourhood |
| 2.2.2 | Reading readiness | 2 | Our Neighbourhood |
| 2.2.3 | Letter recognition | 8 | Our Neighbourhood |
| 3.2.1 | Print awareness | 3 | Our School |
| 3.2.2 | Reading syllables | 2 | Our School |
| 4.2.1 | Visual discrimination | 3 | Our Market |
| 4.2.2 | Letter-sound correspondence | 4 | Our Market |
| 4.2.3 | Reading syllables | 2 | Our Market |
| 5.2.1 | Animal names reading | 3 | Animals |
| 6.2.1 | Weather symbols reading | 2 | Weather Conditions |
| 7.2.1 | Water words reading | 2 | Water |
| 8.2.1 | Time words reading | 2 | Time |
| 9.2.1 | Transport words reading | 2 | Transport |

### Writing

| Sub-strand | Name | Lessons | Theme |
|------------|------|---------|-------|
| 1.3.1 | Writing readiness | 2 | Greetings and Farewell |
| 2.3.1 | Letter writing | 6 | Our Neighbourhood |
| 2.3.2 | Writing practice | 2 | Our Neighbourhood |
| 3.3.1 | Drawing and colouring pictures | 1 | Our School |
| 3.3.2 | Writing syllables | 2 | Our School |
| 4.3.1 | Eye-hand coordination | 2 | Our Market |
| 4.3.2 | Writing letters of the alphabet | 2 | Our Market |
| 5.3.1 | Writing animal names | 3 | Animals |
| 6.3.1 | Weather word writing | 2 | Weather Conditions |
| 7.3.1 | Water word writing | 2 | Water |
| 8.3.1 | Time word writing | 2 | Time |
| 9.3.1 | Transport word writing | 2 | Transport |

**Total PP2 lessons: ~105** across 3 strands, 44 sub-strands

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
