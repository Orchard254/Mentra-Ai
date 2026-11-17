# datasets/curricula â€” the curriculum track (only curriculum lives here)

**This folder is for curricula only.** A curriculum is a verified, ordered
sequence of lessons with splits (train / development / held-out), preregistered
gates and provenance receipts â€” not an experiment, not a fixture, not a
scratchpad. If it isn't a lesson sequence, it doesn't belong here.

## What is here now

| Path | Curriculum | Stage mapping |
|---|---|---|
| `Foundation/` | Owner-authorized six-skill lesson pool: 23,891 TRAIN + 2,381 public DEVELOPMENT records; metadata requires one selected skill slice at a time | Available initial **F1** SAME/DIFFERENT candidate; later slices remain available when directed |
| `english/pp1_g3_mixed_english_source_v0.5.0/` | Mixed/ungraded pilot plus PP1â€“G3 English source v0.5.0 â€” 216 records (184 TRAIN + 32 DEV) | Academy English line (prerequisite to the future KICD pathway) |
| `english/pp1_pp2_foundational_literacy_v0.6.0/` â€¦ `english/pp1_g3_copying_snapshot_v0.11.0_candidate/` | PP1/PP2 and G1â€“G3 staging batches, cumulative snapshots and preregistered answer-masked lesson candidates | Academy English line, pre-curriculum/staging |
| `english/academy_native_v12_copy_drill` â€¦ `v13_selection_drill` | Randomized copying/selection drill candidates (**untracked, in flight**) | Academy English line, candidates |
| `k0/` | K0 alphabet lesson public DEVELOPMENT exercises â€” 255 teaching / 120 validation / 120 diagnostic | **K0** (staged) |
| `english/kicd_alignment_editorial_2026-11-15`, `english/unapproved_implicit_teaching_alternatives_v0.1.0` | KICD alignment audits and proposed (unapproved) alternatives â€” **not training data** | KICD alignment reviews |

## Rules (binding)

1. **No experiments.** Disposable V2 experiments were deleted at owner
   direction on 2026-11-17; any new experiment requires a new lesson ID on
   `docs/product/CURRICULUM_MAP.md` and never lands in `curricula/`.
2. **No fixtures or smoke files.** `datasets/examples/` is infrastructure only.
3. **No archived V1 material.** `datasets/academy/remediation/` is the V1 archive
   boundary â€” historical reference, never curriculum.
4. **Splits stay separated.** `train` / `development` / held-out (`test_length`)
   are distinct files; sealed examination and probe files are read-only; `dev`
   is never a graduation exam.
5. **Provenance receipts travel with the data.** Never rewrite `source_file`,
   `storage_location`, `source_manifest.jsonl`, `validation.json`,
   `sha256_manifest.json` or archive-pinned files (e.g. the Reasoning Primitives
   README) to "fix" paths â€” receipts are historical; the catalog
   (`docs/operations/DATASETS.md`) records the current mapping.
6. **One continuing student.** Adding a lesson here never authorizes training;
   learning runs require their own preregistration and gates.
7. **KICD materials**, when they are added, land here as new versioned curriculum
   stages â€” authorized by the owner, verified, and preregistered first.

## Relationship to `datasets/` as a whole

`datasets/` is now split into two zones â€” the **curriculum** (this folder) and
the **non-curriculum** (everything else; see `../README.md`). Both are inventoried
in the catalog: `docs/operations/DATASETS.md` and `dataset-catalog.json`.
