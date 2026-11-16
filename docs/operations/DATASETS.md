# Mentra dataset catalog

**Status (2026-11-17): read-only inventory.** This document and the companion
machine-readable [`dataset-catalog.json`](dataset-catalog.json) describe every
dataset unit under `datasets/` as it exists on disk. The **2026-11-17 merge**
(commit `4e959ba`) relocated `data/curricula/…` to `datasets/curricula/…`
(62 tracked renames at 100% similarity, plus the untracked `v12_copy_drill` and
`v13_selection_drill` moved untouched); this catalog was regenerated against the
merged tree, so all paths below are the new ones. Provenance receipts
(per-record `storage_location`, `source_manifest.jsonl`, `validation.json`,
`audit_summary.json`, historical research reports) were deliberately left
byte-identical; they are historical records, not live pointers — nothing in
`src/` or `tests/` resolves them as paths.

Machine-readable companion: `dataset-catalog.json`
(schema `mentra-dataset-catalog-v1`, one `entries[]` object per unit, per-file
SHA-256, line counts, uniqueness of location, git tracked/untracked/modified
flags and a curated `status`). Regenerate the mechanical facts by re-running the
inventory against a clean tree; **update both files together** in any future
data change.

## Scope and method

- **In scope:** `datasets/**` in the merged tree (33 units, 153 files,
  52,334,465 bytes). There is no longer a `data/` root.
- **Method:** files were hashed, counted and git-status-flagged in one read-only
  pass; this catalog never moved, merged or modified dataset content. (The
  separate 2026-11-17 staging of `datasets/curricula/mentra_reasoning_primitives_v01/`
  and `docs/product/REASONING_PRIMITIVES.md` was an owner-approved operation,
  commit `6028988`, merged here from `main`.)
- **Excluded:** `output/`, `runs/`, `checkpoints/`, `dist/`, `reports/` â€”
  generated artifacts, git-ignored, not canonical datasets.
- **Verification at generation time:** every `.jsonl` in scope (91 files) was
  parsed; **0 parse errors**. Line and byte counts, SHA-256 hashes and git
  state are a snapshot as of 2026-11-17; untracked/modified units change
  without notice (see "In-flight data" below).
- **Nothing here grants approval.** Presence in the catalog, hashes, or clean
  JSON parsing imply nothing about model capability, educator acceptance or
  grade alignment.

## Two zones inside `datasets/` (decided 2026-11-17)

The repository now uses **one** root (`datasets/`) with two zones, enforced by
[`datasets/README.md`](../../datasets/README.md) and
[`datasets/curricula/README.md`](../../datasets/curricula/README.md):

| Zone | Holds | Examples |
|---|---|---|
| `datasets/curricula/` — **curriculum only** | Verified, ordered lesson sequences with splits, receipts and preregistered gates: the Mentra Reasoning Primitives foundation block (F1–F4) and the Academy English line (toward KICD) | `curricula/mentra_reasoning_primitives_v01/`, `curricula/english/academy_native_v05/`, candidates v06–v13 |
| `datasets/` — **everything else** | Smoke fixtures, the V2 dev corpus, K0 public exercises, the archived V1 remediation, disposable experiments | `examples/`, `language/`, `academy/`, `echo/`, `numbers/` |

The curriculum boundary (no experiments, no fixtures, no V1 archive, splits
separated, provenance receipts travel with the data, one continuing student) is
binding. `datasets/curriculum` (singular, without the `a`) does not exist and
must not be created.

## Status legend

| Status | Meaning |
|---|---|
| `v2-active` | Directly used by the current V2 development track |
| `infrastructure-fixture` | Smoke fixtures only; not training data |
| `v2-curriculum-canonical` | Canonical Academy English corpus (v0.5.0) |
| `v2-curriculum-candidate` | Validated but non-canonical union candidate |
| `v2-curriculum-staging` | Source batch staged for a one-time verified union; do not train directly |
| `v2-lesson-candidate` | Pre-registered answer-masked lesson candidate (V2); no mastery claim |
| `v2-experiment` | Disposable V2 learning experiment; see unit notes for verdicts |
| `academy-k0-public-dev` | K0 public development exercises; not graduation evidence |
| `archived-v1` | V1/F-series historical reference; archive boundary applies |
| `audit-artifact` | Review/audit record; not training data |
| `proposal-artifact` | Unapproved proposals; `approved_for_training:false` |
| `junk-candidate` | Non-dataset debris; deletion requires owner confirmation |
| `reasoning-block-staged` | Mentra Reasoning Primitives v0.1.0, verified and staged; arrangement in `docs/product/REASONING_PRIMITIVES.md` |

Git state per unit: `tracked` = fully committed; `untracked` = contains files
absent from git; `modified` = contains uncommitted changes to tracked files.

## Policy invariants (all units)

1. **Sealed examination files are read-only** (see list below). They must never
   be used as training input or for adaptive tuning decisions
   ([SECURITY.md](SECURITY.md)). Labeling them here does not weaken that rule.
2. **V1 archive boundary.** `datasets/academy/remediation/` (F-series) is
   historical reference only. Do not extend it with new V1 qualification work.
3. **Canonical Academy corpus.** The only canonical Academy English training
   input is `datasets/curricula/english/academy_native_v05/documents.jsonl`
   (per its README). Staging batches and candidates are **not** added ad hoc.
4. **Untracked â‰  accepted.** In-flight units are working-tree experiments, not
   committed, reviewed or provenance-final datasets.
5. **Frozen tokenizer.** No catalog operation refits the frozen 4096-token
   tokenizer; bulk corpus changes invalidate V2 lineage claims.
6. **No KICD/OER reproduction.** All units reference official KICD materials as
   topic inspiration only; provenance notes are per unit in the JSON.

## The catalog at a glance

### V2-active and infrastructure (2 units)

| Unit | Status | Git | Files | Bytes |
|---|---|---|---|---|
| `datasets/language` | v2-active | tracked | 2 | 36,508 |
| `datasets/examples` | infrastructure-fixture | tracked | 2 | 718 |

### Academy English curriculum (`datasets/curricula/english/`, 14 units)

| Unit | Status | Git | Files | Notes |
|---|---|---|---|---|
| `academy_native_v05` | v2-curriculum-canonical | tracked | 4 | 216 records (184 TRAIN + 32 DEV); the canonical corpus |
| `academy_native_v06_candidate` | v2-curriculum-candidate | tracked | 3 | Validated union v05 + batches 04â€“06; 284 records; **not canonical** |
| `academy_native_v07_interaction_candidate` | v2-lesson-candidate | tracked | 5 | Teacher-emphasis interaction; preregistered; +2 sealed catalogs |
| `academy_native_v08_identity_dialogue` | v2-lesson-candidate | tracked | 5 | Answer-masked identity/dialogue; +2 sealed catalogs |
| `academy_native_v09_selection` | v2-lesson-candidate | tracked | 4 | Answer-masked selection; +1 sealed catalog |
| `academy_native_v10_selection_large` | v2-lesson-candidate | tracked | 4 | Selection, large recombination; +1 sealed catalog |
| `academy_native_v11_copying` | v2-lesson-candidate | tracked | 4 | Answer-masked copying; +1 sealed catalog |
| `academy_native_v12_copy_drill` | v2-lesson-candidate | **untracked** | 4 | Randomized copying drill, 13,465 TRAIN; +1 sealed transfer catalog (32) |
| `academy_native_v13_selection_drill` | v2-lesson-candidate | **untracked** | 4 | Randomized selection drill, 20,065 TRAIN; +1 sealed transfer catalog (32) |
| `academy_batch04_v0.6.0` | v2-curriculum-staging | tracked | 8 | 40 records, TRAIN + DEVELOPMENT; staging only |
| `academy_batch05_v0.7.0` | v2-curriculum-staging | tracked | 5 | 12 TRAIN + 4 DEV + 24 guided questions; staging only |
| `academy_batch06_grounded_reading_v0.8.0` | v2-curriculum-staging | tracked | 4 | 9 TRAIN + 3 DEV stories + 27 guided questions; staging only |
| `editorial_kicd_alignment_2026-11-15` | audit-artifact | tracked | 4 | 53 flagged documents; 72 unmapped experimental records |
| `implicit_teaching_alternatives_v0.1.0` | proposal-artifact | tracked | 3 | 12 proposals, `approved_for_training:false` |

### Academy K0 and archived V1 (2 units)

| Unit | Status | Git | Files | Notes |
|---|---|---|---|---|
| `datasets/academy/k0` | academy-k0-public-dev | tracked | 3 | 255 teaching / 120 validation / 120 diagnostic |
| `datasets/academy/remediation` | archived-v1 | tracked | 18 | F-series position remediation; manifest.json pinned |

### Reasoning Primitives block (1 unit)

| Unit | Status | Git | Files | Notes |
|---|---|---|---|---|
| `datasets/curricula/mentra_reasoning_primitives_v01` | reasoning-block-staged | tracked | 9 | 28,800 verified records, six skills; arrangement RP-1..RP-7 in `docs/product/REASONING_PRIMITIVES.md`; not yet trained |

### Echo / teacher-repeat and numbers experiments (14 units)

| Unit | Status | Git | Files | Notes |
|---|---|---|---|---|
| `datasets/echo/letter_v0.1.0` â€¦ `v0.4.0` | v2-experiment | untracked | 3 each | Earliest letter-echo lineage; 4 sealed probes each |
| `datasets/echo/teacher_repeat_v0.5.0` | v2-experiment | untracked | 4 | v1 schema; 1561 TRAIN / 32 val / 16 exam |
| `datasets/echo/teacher_repeat_v0.6.0` â€¦ `v0.8.0` | v2-experiment | untracked | 4 each | Dialogue format; 1561 TRAIN each |
| `datasets/echo/teacher_repeat_v0.9.0` â€¦ `v1.1.0` | v2-experiment | untracked | 4 each | Expanded; 2813 TRAIN / 96 val / 16 exam |
| `datasets/echo/teacher_repeat_v1.2.0` | v2-experiment | tracked | 5 | v8 schema; 2885 TRAIN / 160 val / 16 exam; RESULT.json |
| `datasets/echo/teacher_role_confirmation_v0.1.0` | v2-experiment | tracked | 3 | 24-scenario confirmation diagnostic; no training |
| `datasets/numbers/echo_v0.1.0` | v2-experiment | untracked + modified | 10 | 38 docs; hash-pinned probes; measured verdict **rejected** (`development_did_not_improve`, `retention_failed:letters`); no promotion |

### Junk candidates (not yet removed)

| Unit | Status | Content |
|---|---|---|
| `mentra/__pycache__/` (root) | junk-candidate | Only git-ignored bytecode; no source on disk |

## Sealed examination files (26) â€” never training input

- `datasets/curricula/english/academy_native_v0{7,8,9,10,11,12,13}_*/â€¦*-examination.jsonl` (9; v12/v13 untracked)
- `datasets/echo/letter_v0.{1,2,3,4}.0/probes.jsonl` (4)
- `datasets/echo/teacher_repeat_v0.{5,6,7,8,9}.0/examination.jsonl` (5)
- `datasets/echo/teacher_repeat_v1.{0,1,2}.0/examination.jsonl` (3)
- `datasets/echo/teacher_role_confirmation_v0.1.0/examination.jsonl` (1)
- `datasets/numbers/echo_v0.1.0/probes/{transfer,retention,base_generation}.jsonl` and `diagnostic_one_digit/probes.jsonl` (4)

The exact per-unit file roles are enumerated in `dataset-catalog.json` under
`files[].role` (`corpus`, `train`, `validation`, `exam`, `guided-questions`,
`sealed-exam`, `readme/notes`, `metadata`, `junk`). Note: `exam` marks the
level-4 length-generalisation sets (`â€¦/test_length/reasoning_drills.jsonl`) â€”
promotion evidence, never training input â€” distinct from `sealed-exam`.

## In-flight data (untracked/modified), as of 2026-11-17

- `datasets/echo/letter_v0.1.0`â€“`v0.4.0`, `teacher_repeat_v0.5.0`â€“`v1.1.0` â€”
  untracked experiment iterations; hashes in the catalog are snapshots.
- `datasets/numbers/echo_v0.1.0/` â€” `MANIFEST.json`, `lesson_config.json`,
  `probes/retention.jsonl`, `probes/transfer.jsonl` modified; `diagnostic_one_digit/`
  and `probes/base_generation.jsonl` untracked. This is active V2 experiment
  work; the catalog does not modify or freeze it.
- `datasets/curricula/english/academy_native_v12_copy_drill/` and
  `academy_native_v13_selection_drill/` â€” untracked randomized drill candidates
  (13,465 / 20,065 TRAIN documents; preregistered, answer-masked; no mastery
  claim). Their sealed transfer catalogs (32 items each) are read-only.
- `datasets/curricula/mentra_reasoning_primitives_v01/` â€” owner-approved, hash-verified
  and staged 2026-11-17 (commit `6028988`, fast-forwarded to `main`); tracked,
  not in-flight.
- `datasets/curricula/english/academy_native_v07_â€¦` through `v11_â€¦` and the
  builder scripts were committed as `216875c` (reachable from `origin/main`);
  earlier snapshots of this catalog predating that commit would have listed
  them as untracked.

## What this catalog does not do

- No dataset files were moved, deleted, merged, deduplicated or rewritten to
  produce this catalog (the 2026-11-17 staging of the Reasoning Primitives
  block was a separate, owner-approved operation: commit `6028988`; it removed
  one stale git-ignored `.pyc` and added 9 new files).
- No dataset content was read into any training path.
- No CI, remote compute, training or examination was run.
- Merging `data/` and `datasets/` into one canonical root (or retiring stale
  versions such as the letter-echo lineage) is a separate owner decision; this
  catalog is the inventory such a decision would use.

## References

- [dataset-catalog.json](dataset-catalog.json) â€” machine-readable detail
- [REASONING_PRIMITIVES.md](../product/REASONING_PRIMITIVES.md) â€” Reasoning Primitives block arrangement and gates
- [SECURITY.md](SECURITY.md), [CHECKPOINTS.md](CHECKPOINTS.md), [V2_LANGUAGE.md](V2_LANGUAGE.md)
- Academy corpus policy: `datasets/curricula/english/academy_native_v05/README.md`
- [AGENTS.md](../../AGENTS.md) â€” V2 active track, V1 archive boundary
