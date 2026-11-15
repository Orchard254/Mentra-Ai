# Mentra Academy — dataset coverage v0.2.0

School grade labels indicate **provisional learning material assignments**, not KICD certification, completed schooling or skill mastery. The Academy competency stages and Kenyan school grades are distinct.

| School grade | Provisional competencies | Training questions | Public development questions | Original source documents | Status |
|---|---:|---:|---:|---:|---|
| PP1 | 5 | 134 | 49 | 35 | Draft; no student mastery |
| PP2 | 10 | 284 | 99 | 34 | Draft; no student mastery |
| G1 | 18 | 496 | 166 | 46 | Draft; no student mastery |
| G2 | 19 | 470 | 164 | 47 | Draft; no student mastery |
| G3 | 12 | 244 | 96 | 50 | Draft; no student mastery |

**Pre-grade foundations:** 18 F1–F4 competencies; 536 training questions; 180 public development prompts.

**Unassigned original source documents:** 116, distinct from these Academy-grade assignments.

Grade assignments overlap; do not add grade table counts together as if they were unique records. Unique inventory: **53 competencies, 1410 TRAIN exercises, 491 public development prompts, 106 worked examples, 53 text illustrations, and 49 contrastive pairs**.

Of the 491 public prompts, 106 have no published answer key and 385 are explicitly *public scored diagnostics* with teacher-only keys. None is a protected/sealed examination. Independent examination datasets must be created and kept outside the repository.

The 328 English source documents (269 train, 59 development) live in `data/curricula/english/` and are **not additional attempt-first exercises**. 212 source documents have grade labels and 116 remain unassigned; source-to-grade assignments are provisional.

## Readiness

- Structural integrity: **19/19 checks passed** (see `qa_report.json`).
- Rule-consistency spot/secondary parser validation of 1353 newly generated items: **0 mismatches**; this is not independent pedagogical certification.
- 132 new open-ended writing items: **human or validated rubric required**.
- All 53 lesson cards remain draft; official neural training/Academy graduation approval remains **disabled**.
- True family-disjoint independent transfer, sealed confirmation exams, teacher/grade review and real neural learning measurements remain pending.
- Grade 4 onward, mathematics, Kiswahili, science, speech and image-learning datasets are **outside the scope** of this first text/language course.

The working branch's coding agent can load this dataset via the `manifest.json` file list without modifying the historical source material.
