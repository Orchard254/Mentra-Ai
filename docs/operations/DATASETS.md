# Mentra dataset catalog

**Status (2026-11-17): read-only inventory.** One root (`datasets/`), two zones
(curriculum vs supporting). Companion machine-readable file:
[`dataset-catalog.json`](dataset-catalog.json) (schema `mentra-dataset-catalog-v1`,
per-file SHA-256, line counts, git state, curated `status`). Regenerate with the
inventory pass described below and **update both files together**.

## Scope and method

- **In scope:** `datasets/**` in the working tree (**19 units, 95 files, 45,798,306 bytes**, as of the 2026-11-17 consolidation).
- **Method:** hashed, counted and git-flagged read-only pass. Nothing in the tree was moved, merged or modified by catalog generation.
- **Verification at generation time:** every `.jsonl` parsed; **0 parse errors**. Hashes/counts are a snapshot; untracked units change without notice.
- **Nothing here grants approval** — presence, hashes or clean parsing imply nothing about capability.

## Two zones inside `datasets/`

| Zone | Holds |
|---|---|
| `datasets/curricula/` — **curriculum only** | Reasoning Primitives foundation block (F1–F4), Academy English line (toward KICD), `curricula/k0/` alphabet exercises |
| `datasets/` — **supporting only** | `examples/` (smoke fixtures), `language/` (V2 dev corpus), `academy/remediation/` (V1 archive) |

Rules: `datasets/README.md` and `datasets/curricula/README.md`. KICD-aligned material lands here only after the foundation block passes. `data/` no longer exists (merged 2026-11-17, commit `4e959ba`).

## Policy invariants

1. **Sealed examination/probe files are read-only** (see list). Never training input, never for adaptive tuning ([SECURITY.md](SECURITY.md)).
2. **V1 archive boundary:** `datasets/academy/remediation/` is historical reference only; untouchable.
3. **Canonical Academy English training input:** `datasets/curricula/english/academy_native_v05/documents.jsonl` only (per its README). Staging batches/candidates are not added ad hoc.
4. **Untracked ≠ accepted** — in-flight units are working-tree experiments.
5. **Frozen 4096 tokenizer** is never refit by catalog operations.
6. **No KICD/OER reproduction** anywhere; provenance per unit below.

## Catalog at a glance

### Curriculum (16 units)

| Unit | Status | Git | Files | Bytes |
|---|---|---|---|---|
| `curricula/english/academy_native_v05` | v2-curriculum-canonical | tracked | 4 | 504,699 |
| `curricula/english/academy_native_v06_candidate` | v2-curriculum-candidate | tracked | 3 | 522,919 |
| `curricula/english/academy_native_v07_interaction_candidate` | v2-lesson-candidate | tracked | 5 | 558,118 |
| `curricula/english/academy_native_v08_identity_dialogue` | v2-lesson-candidate | tracked | 5 | 599,588 |
| `curricula/english/academy_native_v09_selection` | v2-lesson-candidate | tracked | 4 | 633,669 |
| `curricula/english/academy_native_v10_selection_large` | v2-lesson-candidate | tracked | 4 | 1,120,775 |
| `curricula/english/academy_native_v11_copying` | v2-lesson-candidate | tracked | 4 | 1,537,211 |
| `curricula/english/academy_native_v12_copy_drill` | v2-lesson-candidate | **untracked** | 4 | 10,066,110 |
| `curricula/english/academy_native_v13_selection_drill` | v2-lesson-candidate | **untracked** | 4 | 14,575,287 |
| `curricula/english/academy_batch04_v0.6.0` | v2-curriculum-staging | tracked | 8 | 86,267 |
| `curricula/english/academy_batch05_v0.7.0` | v2-curriculum-staging | tracked | 5 | 38,345 |
| `curricula/english/academy_batch06_grounded_reading_v0.8.0` | v2-curriculum-staging | tracked | 4 | 40,406 |
| `curricula/english/editorial_kicd_alignment_2026-11-15` | audit-artifact | tracked | 4 | 49,033 |
| `curricula/english/implicit_teaching_alternatives_v0.1.0` | proposal-artifact | tracked | 3 | 21,591 |
| `curricula/mentra_reasoning_primitives_v01` | reasoning-block-staged | tracked | 9 | 15,176,377 |
| `curricula/k0` | academy-k0-public-dev | tracked | 3 | 137,775 |

### Supporting (3 units)

| Unit | Status | Git | Files | Bytes |
|---|---|---|---|---|
| `examples` | infrastructure-fixture | tracked | 2 | 718 |
| `language` | v2-active | tracked | 2 | 36,508 |
| `academy/remediation` | archived-v1 | tracked | 18 | 92,910 |

## Sealed examination files (9) — never training input

- `datasets/curricula/english/academy_native_v0{7,8}_*`: 2 transfer + 2 retention (4)
- `datasets/curricula/english/academy_native_v{09,10,11}_*/transfer-examination.jsonl` (3)
- `datasets/curricula/english/academy_native_v{12,13}_*/transfer-examination.jsonl` (2; v12/v13 untracked)

`exam` role (level-4 `test_length` generalisation sets) counts separately — see `dataset-catalog.json` → `files[].role`; roles: `corpus`, `train`, `validation`, `exam`, `guided-questions`, `sealed-exam`, `readme/notes`, `metadata`.

## Consolidation log (owner decisions, 2026-11-17)

1. `data/` merged into `datasets/curricula/` — 62 byte-identical renames (commit `4e959ba`).
2. `datasets/echo/` (letter lineages + teacher-repeat v0.5.0–v1.2.0, 26 units) — **deleted**, at owner direction; recoverable from git history.
3. `datasets/numbers/echo_v0.1.0/` — **deleted**, at owner direction; recoverable.
4. `datasets/academy/k0/` → `datasets/curricula/k0/` — git-renamed, tests updated.
5. Root `mentra/__pycache__/` (git-ignored bytecode) — deleted.
6. Kept: `language/` (V2 tokenizer corpus + tests), `examples/` (quickstart), `academy/remediation/` (V1 archive boundary).

## What this catalog does not do

- No dataset files were moved/deleted/rewritten by catalog generation.
- No dataset content was read into any training path; no CI/remote run/training/examination was executed.

## References

- [dataset-catalog.json](dataset-catalog.json) — machine-readable detail
- [REASONING_PRIMITIVES.md](../product/REASONING_PRIMITIVES.md) — RP-1..RP-7 arrangement and gates
- [CURRICULUM_MAP.md](../product/CURRICULUM_MAP.md) — binding lesson plan
- [SECURITY.md](SECURITY.md), [CHECKPOINTS.md](CHECKPOINTS.md), [V2_LANGUAGE.md](V2_LANGUAGE.md)
- [AGENTS.md](../../AGENTS.md) — V2 active track, V1 archive boundary
