# Mentra dataset coverage — attempt-first v0.1.0

This status distinguishes source-document grade tags, tentative lesson-to-grade pointers and actual graduated skills. A pointer may occur in multiple school grades. **No school grade is complete, approved, or demonstrably learned.**

| School level | Original English source documents | Provisional lesson pointers | Status |
|---|---:|---:|---|
| PP1 | 35 | 5 | Provisional draft; not certified or learned |
| PP2 | 34 | 10 | Provisional draft; not certified or learned |
| Grade 1 | 46 | 18 | Provisional draft; not certified or learned |
| Grade 2 | 47 | 19 | Provisional draft; not certified or learned |
| Grade 3 | 50 | 12 | Provisional draft; not certified or learned |
| Unassigned / mixed | 116 | 18 | Provisional draft; not certified or learned |
| **Total source documents** | **328** | — | **Draft** |

There are **53 unique Academy competencies** across stages F1 (4), F2 (4), F3 (5), F4 (5), K0 (5), K1 (5), K2 (6), P1 (7), P2 (6) and P3 (6). F1–F4 are pre-grade foundations, not Kenyan school grades.

This adapter provides 106 teacher-only worked examples, 265 teaching steps/levels, 310 TRAIN exercises (204 guided including 49 contrastive pairs, plus 106 independent first attempts), and 106 public development prompts without answer keys.

The 328 original English source documents remain in `data/curricula/english/`; the attempt-first records are derived from existing lesson and exercise banks in `data/curricula/academy_materials_v1/` with original IDs and source Git blob SHAs. They are *not* 328 new attempt-first exercises.

## Readiness to train

- Structural validation: all 16 integrity checks passed, including no exact case-sensitive TRAIN/public-dev prompt overlap.
- A scoped answer checker validated 144 of 310 training items in F2–F4/K0–K1 without mismatches. Remaining items require other verifiers and/or human editorial review.
- Actual school-grade alignment: **not certified**.
- Lesson approval for substantive neural training: **not granted**.
- Independent unseen transfer gold and protected examination sets: **not prepared**.
- Current count of varied exercises per skill: **insufficient for a credible mastery claim**.
- No GPU, CPU model training or PyTorch integration tests were run as part of this dataset commit.

Next work: coding agent integrates the v1 adapter with the neural lesson engine; content team checks factual/grade appropriateness and prepares larger family-isolated training/transfer sets and protected exams. Only then enable official curriculum training and report measured mastery.

See `qa_report.json` for machine-readable per-competency counts. Keep the current accepted model and frozen tokenizer untouched.
