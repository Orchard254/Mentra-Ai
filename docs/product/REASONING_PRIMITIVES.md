# Mentra Reasoning Primitives v0.1.0 â€” curriculum arrangement

**Status (2026-11-17): dataset staged and verified; curriculum arranged; NOT yet trained.**
Training any lesson requires the preregistered run protocol below and owner activation.
This document defines the order, the gates and the definition of "confident".
Authority: [LEARNING_CONTRACT.md](LEARNING_CONTRACT.md), [AGENTS.md](../../AGENTS.md).

## Provenance and integrity

- **Archive:** `mentra_reasoning_primitives_v01.zip` (from the owner-supplied
  `Mentra_Reasoning_GitHub_Upload_SAFE.zip`), SHA-256
  `1415d8f7cfc2fa17f70caa43671942471ab6bb647da7a7dc346b548fa14d915e` â€” matched.
- **Staged at:** `datasets/curricula/mentra_reasoning_primitives_v01/` (9 files, 14.7 MB).
- **Internal manifest:** all 8 packaged files hash-verified against
  `metadata/sha256_manifest.json`; archive testzip clean; path traversal / absolute path /
  symlink / duplicate checks clean.
- **Independent re-solve (run 2026-11-17):** 28,800 records, **0 failures**,
  **28,800 unique prompts**, no cross-split overlap.
- **Splits:** train 23,999 (levels 1â€“3) Â· dev 2,401 (levels 1â€“3) Â· test_length 2,400 (level 4 only).
- **Content:** programmatic, deterministic (seed 1337); answers computed by code and
  re-derived by `generator/verify.py`; original Mentra content, owner-review license
  (`license_status: original_programmatic_owner_review`).

## The one-line idea

Six tiny reasoning skills, taught one lesson at a time, in prerequisite order â€”
SAME/DIFFERENT first, transitive relationships last â€” with a sealed level-4 exam
that can only be passed by generalizing, not by memorizing.

## Lesson order (binding for this block)

Contract mapping: this block *is* the F1→F4 curriculum stage content.
The echo/copy line was **deleted at owner direction on 2026-11-17**; its
content is recoverable from git history. Any future F2 attempt requires a
preregistered amendment before training. Order: **F1 → F2 → F3 → F4**, one continuing student.

| # | Lesson | `stage` | Contract stage | Train rows | Exam (never-trained) |
|---|---|---|---|---|---|
| 1 | Same or different? | `same_different` | **F1** input-dependent | 4,000 (3,999 SD) | dev + test_length (L4) |
| 2 | F2 lesson (deleted lineage) | echo | **F2** copying | deleted 2026-11-17 | requires preregistered F2 amendment + fresh run |
| 3 | Find the match | `matching` | **F3** formal relations | 4,000 | dev + test_length (L4) |
| 4 | Position in the line | `position` | **F3** | 4,000 | dev + test_length (L4) |
| 5 | Count the items | `quantity` | **F3/F4** | 4,000 | dev + test_length (L4); **per-level minimums mandatory** |
| 6 | Sort the sequence | `ordering` | **F4** rules/transformations | 4,000 | dev + test_length (L4) |
| 7 | Who is oldest? | `relationships` | **F4** | 4,000 | dev + test_length (L4) |
| â€” | **Confidence examination** | all six | â€” | â€” | test_length + private sealed set (below) + retention of all earlier lessons |

Prerequisites are cumulative: lesson N may not start before lessons 1..N-1 pass
their promotion gates on the same student lineage. `quantity` level 1â€“2 is
under-represented in train (de-duplicated away) â€” per-level thresholds below
catch this; do not lower them because the split is imbalanced.

## Data policy (all lessons)

- Train on the `text` field (`Question: â€¦\nAnswer: â€¦`); **answer-masked loss** if the
  trainer supports it, else whole-text with explicit declaration.
- Tokenizer: **never refit the frozen 4096**; byte fallback covers `â—â– â–²â˜…â—†â™¥`.
- Per-record BOS/EOS; no cross-record packing; fit splits never bleed into exams.
- Mix with verified Academy English/V2 data only through declared, accounted recipes â€”
  never silently; these drills teach form, not language variety.
- ~15% declared rehearsal of earlier lessons per new lesson; optimizer handling and
  reset declared per lesson; parent/child checkpoint hashes recorded.
- Student mistakes are diagnostics, never training targets; remediation = bounded
  corrective data, then re-examine.

## Definition of "confident" (preregistered here, 2026-11-17)

A lesson is **promoted** only when ALL hold:

1. New skill: **â‰¥ 95% exact-answer accuracy on `dev`** (2,401 unseen records, levels 1â€“3), measured by the independent answer check, not training loss.
2. Generalization: **â‰¥ 90% on `test_length`** (level 4: longer lists / bigger numbers / more entities than any training item).
3. `quantity` only: **â‰¥ 90% at each level 1, 2 and 3 on dev** (guard against the known level-3 skew).
4. Retention: zero regression below acceptance thresholds on every previously accepted lesson, re-examined on this checkpoint.
5. Immutability: parent/child hashes + dataset fingerprints recorded; no promotion without verifier sign-off.

The block is **complete and "confident"** only when all six lessons are promoted
under these gates **and** a **private sealed examination** passes: generate it with
`generator/generate.py` using a **new, unpublished seed**, keep it **outside the
repository** (never committed, never in `data/` or `datasets/`), and do not tune
against it. `dev` is explicitly not sealed; `test_length` alone is not sufficient
for release claims.

## Execution order (do not reorder)

1. RP-1 `same_different` (F1) â€” first, per the binding F1-before-F2 order.
2. F2 echo hardening â€” the existing branch work (`teacher_repeat`, identity/selection lessons) proceeds unchanged.
3. RP-2 â†’ RP-6 in order.
4. Confidence examination + learning report per lesson (acquisition, transfer, retention, cost).

## Known limits and obligations

- Templated synthetic data: scores may saturate quickly; `test_length` and the private sealed set are the real tests.
- Level-4 length generalization is demanded by construction here â€” treat < 90% as failure, not near-miss.
- No claim of English competence, reasoning "intelligence", or Academy graduation follows from this block; it is F1â€“F4 foundation evidence.
- License: `original_programmatic_owner_review` â€” public release, external reuse or publication of model outputs is an owner decision, not inferred from the repo.
- **In-flight note:** unrelated V2 experiments (numbers echo rejected verdict, teacher_repeat series) are unaffected by this staging; keep TRAIN/exam separation intact everywhere.

## What this arrangement does NOT do

No tokenizer refit, no training run, no checkpoint promotion, no GitHub release,
no K0 promotion, no weakening of any gate. Those require their own preregistered
actions per lesson.
