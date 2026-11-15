# Attempt-first dataset adapter v0.1.0

This is an additive, reversible curriculum enrichment for Mentra V2. It preserves all original source records and makes the 53 existing lesson cards usable by an attempt-first controller through an explicit versioned loader.

**Do not treat this as model training approval.** The source release remains frozen, and no protected examinations have been authored. The coding agent may use its own synthetic fixtures to test the architecture; live training requires editorial review and explicit approval.

Each lesson has the original learning objective, prerequisite chain, provisional school-grade targets, original teacher explanations, three tailored progressive text hints, a teaching-only text illustration, a worked-example stage, a guided-practice stage, and two worked examples with teacher-only answers and intermediate steps. These are written text and symbolic illustrations only; no image understanding is claimed.

The `train_guided.jsonl` and `train_independent.jsonl` files (separate commits) distinguish `student_first_attempt.prompt` from `teacher_only.expected_answer`. The engine must show only the student payload for its initial attempt. The word *independent* in a TRAIN filename means the first attempt happens before feedback; it is not an independent sealed exam.

`public_development_unanswered.jsonl` has no answer keys. Never present its scores as sealed graduation results. Store independent examination items with trusted custody outside Git; protect answer keys from teaching and from repeated adaptive tuning.

For P3 creative or open-ended responses, one sample answer is not necessarily the only correct response. Use a validated rubric and human or trusted semantic review; do not blindly exact-match those answers.

There are very few exercises per skill at present. These materials are aligned structurally, but additional diverse practice, contamination checks, and grade review are necessary for credible full educational training. Grade tags are provisional. Refer to `../academy_materials_v1/GRADE_COVERAGE.md` and the KICD editorial flags before approval.

The current V2 tokenizer, accepted checkpoint lineage, historic research and legacy lesson sources must remain unchanged.

## Expansion pack v0.2.0

The unified file list, counts, provisional school-grade coverage and explicit training/diagnostic separation are maintained in `manifest.json`, `GRADE_STATUS.md` and `DATASET_INTEGRATION.md`. Do not load `public_scored_diagnostic_banks` as training, and do not confuse their public answer keys with protected exams. Source approval flags remain false. 53 lesson cards include 53 text diagrams and 265 scaffold levels; the expansion provides 1410 TRAIN exercises and 491 public development prompts in total.
