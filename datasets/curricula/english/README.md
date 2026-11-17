# English curriculum inventory

## Read this first

This directory contains **original Mentra-authored text**, organized using the
KICD Pre-Primary curriculum page as the curriculum reference:

<https://kicd.ac.ke/cbc-materials/pre-primary/>

The page identifies **Pre-Primary 1 (PP1)** and **Pre-Primary 2 (PP2)**. It is
used for curriculum direction only: no KICD lesson text, exercises, or tables
are copied into these files. The materials here are not KICD-approved, and no
folder is evidence that Mentra has learned a lesson.

**Do not combine folders as training data.** Several `academy_native_*` folders
are cumulative snapshots: a later snapshot already contains the earlier one.
Select one explicitly preregistered lesson or one canonical source file only.

## Lesson and batch map

| Order | Folder | Type | What it covers | Records | Status |
|---|---|---|---|---|---|
| 1 | `pp1_pp2_foundational_literacy_v0.6.0/` | **Ordered PP1/PP2 lesson batch** | See the 20-lesson map below. | 32 TRAIN + 8 DEVELOPMENT; 20 lesson nodes | Authored and staged; no lesson is assessed or train-authorized. |
| 2 | `g1_g3_contextual_reading_v0.7.0/` | G1–G3 contextual-reading batch | Original short reading passages and separate guided comprehension questions. | 12 TRAIN + 4 DEVELOPMENT; 24 public TRAIN-only guided questions | Staged source batch; not a sealed evaluation. |
| 3 | `g1_g3_grounded_narrative_reading_v0.8.0/` | G1–G3 narrative-comprehension batch | Story facts, event sequence, and stated reasons; guided answers are grounded in quotations. | 9 TRAIN + 3 DEVELOPMENT stories; 27 TRAIN-only guided questions | Later-stage preparation; not an examination or a completed lesson. |
| — | `pp1_g3_mixed_english_source_v0.5.0/` | Mixed/ungraded pilot plus PP1–G3 canonical-source candidate | Mixed early literacy, sentences, stories, and paragraphs from earlier original batches. | 184 TRAIN + 32 DEVELOPMENT | Source candidate only; do not merge its contents again with later cumulative snapshots. |
| — | `pp1_g3_cumulative_snapshot_v0.6.0_candidate/` | PP1–G3 cumulative snapshot | The v0.5.0 source plus the PP1/PP2 and G1–G3 Batches 04–06. | 237 TRAIN + 47 DEVELOPMENT | Candidate snapshot; use instead of, not alongside, its source batches. |
| 4 | `pp1_g3_interaction_snapshot_v0.7.0_candidate/` | PP1–G3 bounded dialogue lesson candidate | Answer only the target in the latest teacher instruction and end the turn. | Cumulative snapshot plus 24 TRAIN / 8 DEVELOPMENT interaction items; 12 transfer + 8 retention examination items | Development-only; preregistered, not trained or mastery-certified. |
| 5 | `pp1_g3_identity_dialogue_snapshot_v0.8.0_candidate/` | PP1–G3 identity/dialogue lesson candidate | Answer identity questions and select the emphasized target in the latest teacher turn. | Cumulative snapshot plus identity-dialogue additions; separate transfer and retention catalogs | Development-only; preregistered, not trained or mastery-certified. |
| 6 | `pp1_g3_selection_snapshot_v0.9.0_candidate/` | PP1–G3 bounded selection lesson candidate | Emit only the teacher-selected target and terminate. | Cumulative snapshot plus selection additions; 9 transfer examination items | Development-only; preregistered, not trained or mastery-certified. |
| 7 | `pp1_g3_selection_practice_snapshot_v0.10.0_candidate/` | PP1–G3 larger selection-practice candidate | The same selection behavior with more recombinations. | 949 TRAIN + 153 DEVELOPMENT total snapshot; 9 transfer examination items | Development-only; preregistered, not trained or mastery-certified. |
| 8 | `pp1_g3_copying_snapshot_v0.11.0_candidate/` | PP1–G3 bounded copying lesson candidate | Reproduce an arbitrary requested word exactly and terminate. | 1,501 TRAIN + 217 DEVELOPMENT total snapshot; 12 transfer examination items | Development-only; preregistered, not trained or mastery-certified. |

## Batch 04: the explicit PP1/PP2 lesson order

`pp1_pp2_foundational_literacy_v0.6.0/lesson_graph.jsonl` is the authoritative local lesson
map. It is text-only pedagogy: it does not assess speech, hearing, pronunciation,
handwriting, images, or vision.

| # | Level | Lesson |
|---|---|---|
| 1 | PP1 | Capital and small letters |
| 2 | PP1 | Alphabet neighbours |
| 3 | PP1 | First letter |
| 4 | PP1 | Last letter |
| 5 | PP1 | Changing one letter |
| 6 | PP1 | Word spaces |
| 7 | PP1 | Written greetings |
| 8 | PP1 | My name |
| 9 | PP1 | Family words |
| 10 | PP1 | School objects |
| 11 | PP1 | Home locations |
| 12 | PP1 | Simple actions |
| 13 | PP2 | Printed letter pairs |
| 14 | PP2 | Short words |
| 15 | PP2 | One and many |
| 16 | PP2 | Questions and answers |
| 17 | PP2 | Before and after |
| 18 | PP2 | Negatives and meaning |
| 19 | PP2 | Follow a reference |
| 20 | PP2 | Connected sentences |

## Material that is **not** a lesson

| Folder | Purpose | Rule |
|---|---|---|
| `kicd_alignment_editorial_2026-11-15/` | Editorial alignment review and flags. | Never train directly from it. |
| `unapproved_implicit_teaching_alternatives_v0.1.0/` | Twelve proposed replacements for reviewed text. | `approved_for_training:false`; do not train or silently substitute. |

## How to choose material later

1. Start from one row in the table, not all folders.
2. Use its own `README.md` and, where present, `PREREGISTRATION.json`.
3. Keep TRAIN, DEVELOPMENT, transfer, retention, and sealed evaluation separate.
4. Do not treat public DEVELOPMENT or public examination catalogs as sealed.
5. Do not train unless the owner explicitly authorizes that specific lesson.
