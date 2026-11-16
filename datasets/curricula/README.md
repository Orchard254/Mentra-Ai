# datasets/curricula — the curriculum track (only curriculum lives here)

**This folder is for curricula only.** A curriculum is a verified, ordered
sequence of lessons with splits (train / development / held-out), preregistered
gates and provenance receipts — not an experiment, not a fixture, not a
scratchpad. If it isn't a lesson sequence, it doesn't belong here.

## What is here now

| Path | Curriculum | Stage mapping |
|---|---|---|
| `mentra_reasoning_primitives_v01/` | Mentra Reasoning Primitives v0.1.0 — six symbol-level reasoning skills (`same_different`, `matching`, `position`, `ordering`, `quantity`, `relationships`), 28,800 verified records, levels 1–4 | **F1–F4** foundation block (see `docs/product/REASONING_PRIMITIVES.md`) |
| `english/academy_native_v05/` | Native V2 Academy English corpus v0.5.0 — 216 records (184 TRAIN + 32 DEV) | Academy English line (prerequisite to the future KICD pathway) |
| `english/academy_batch04_v0.6.0` … `academy_native_v11_copying` | Academy English staging batches, validated candidates and preregistered answer-masked lesson candidates | Academy English line, pre-curriculum/staging |
| `english/academy_native_v12_copy_drill` … `v13_selection_drill` | Randomized copying/selection drill candidates (**untracked, in flight**) | Academy English line, candidates |
| `k0/` | K0 alphabet lesson public DEVELOPMENT exercises — 255 teaching / 120 validation / 120 diagnostic | **K0** (staged) |
| `english/editorial_kicd_alignment_2026-11-15`, `english/implicit_teaching_alternatives_v0.1.0` | KICD alignment audits and proposed (unapproved) alternatives — **not training data** | KICD alignment reviews |

## Rules (binding)

1. **No experiments.** Disposable V2 experiments were deleted at owner
   direction on 2026-11-17; any new experiment requires a new lesson ID on
   `docs/product/CURRICULUM_MAP.md` and never lands in `curricula/`.
2. **No fixtures or smoke files.** There is no fixture area in this tree; all content here is curriculum.
3. **No archived V1 material.** The V1 archive (`datasets/academy/remediation/`, since deleted at owner direction) is never added here.
4. **Splits stay separated.** `train` / `development` / held-out (`test_length`)
   are distinct files; sealed examination and probe files are read-only; `dev`
   is never a graduation exam.
5. **Provenance receipts travel with the data.** Never rewrite `source_file`,
   `storage_location`, `source_manifest.jsonl`, `validation.json`,
   `sha256_manifest.json` or archive-pinned files (e.g. the Reasoning Primitives
   README) to "fix" paths — receipts are historical; the catalog
   (`docs/operations/DATASETS.md`) records the current mapping.
6. **One continuing student.** Adding a lesson here never authorizes training;
   learning runs require their own preregistration and gates.
7. **KICD materials**, when they are added, land here as new versioned curriculum
   stages — authorized by the owner, verified, and preregistered first.

## Relationship to `datasets/` as a whole

`datasets/` is now split into two zones — the **curriculum** (this folder) and
the **non-curriculum** (everything else; see `../README.md`). Both are inventoried
in the catalog: `docs/operations/DATASETS.md` and `dataset-catalog.json`.
