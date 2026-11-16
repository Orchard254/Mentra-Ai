# datasets/ — what lives where

**Two zones, one honest rule:** curricula belong in `curricula/`; everything
else is not curriculum. See `curricula/README.md` for the curriculum rules and
`docs/operations/DATASETS.md` + `dataset-catalog.json` for the full inventory,
hashes, sizes and git state of every unit.

## Zone 1 — curriculum (`curricula/`)

Verified, ordered lesson sequences with splits and provenance: the Mentra
Reasoning Primitives foundation block (F1–F4) and the Academy English line
that leads toward KICD materials. **Do not put experiments, fixtures, V1
archives or half-built ideas here.**

## Zone 2 — not curriculum (everything else here)

| Path | What it is | Status |
|---|---|---|
| `examples/` | Tiny explicit train/validation smoke fixtures | Infrastructure fixtures — **never training data** |
| `language/` | `authored.jsonl` — offline V2 development corpus, 29 CC0 original documents | V2-development corpus |
| `academy/k0/` | K0 alphabet lesson public DEVELOPMENT exercises (255 teaching / 120 validation / 120 diagnostic) | Public developmental data — **not a graduation exam** |
| `academy/remediation/` | F-series position/comparison remediation package (manifest-pinned) | **Archived V1** — historical reference only |
| `echo/` | Letter-echo and teacher-repeat lineages (v0.1–v1.2) and the teacher-role confirmation diagnostic | V2 experiments — candidates, not mastery |
| `numbers/` | Numbers-echo experiment v0.1.0 (rejected verdict recorded; probes corrected) | V2 experiment — do not promote |

## If you are unsure whether something is curriculum

Ask: does it ship with (a) train/development/held-out splits, (b) provenance
and hash receipts, (c) a preregistered lesson order and gates? If no, it does
not go into `curricula/`. When in doubt, put it in the non-curriculum zone and
discuss — misplacing a lesson into the curriculum is worse than leaving
curriculum material in an experiment.

## Binding cautions

- Sealed examination/probe files anywhere in `datasets/` are read-only.
- `datasets/private/`, `datasets/raw/`, `datasets/cache/` are git-ignored on purpose (see `.gitignore`).
- The frozen 4096-token tokenizer is never refit by anything in this folder.
