# datasets/ — what lives where

**One zone: curriculum.** `datasets/` now contains all of the project's
lesson data under `curricula/`, plus this README. See `curricula/README.md`
for the curriculum rules and `docs/operations/DATASETS.md` +
`dataset-catalog.json` for the full inventory (refreshed after every
consolidation).

## `curricula/` only

Verified, ordered lesson sequences with splits, receipts and preregistered
gates: the Mentra Reasoning Primitives foundation block (F1–F4), the Academy
English line (toward KICD), and the K0 alphabet exercises (`curricula/k0/`).
**Nothing else belongs in this tree.**

## 2026-11-17 consolidation log (owner decisions)

1. `data/` merged into `datasets/curricula/` — 62 byte-identical renames
   (commit `4e959ba`).
2. `datasets/echo/` — deleted at owner direction; recoverable from history.
3. `datasets/numbers/` — deleted at owner direction; recoverable from history.
4. `datasets/academy/k0/` → `datasets/curricula/k0/` — git rename, refs updated.
5. Root `mentra/__pycache__/` deleted.
6. `datasets/academy/remediation/`, `datasets/language/`, `datasets/examples/`
   — deleted by the owner 2026-11-17 (this tree).
7. This file and `curricula/README.md` are the only entry points left.

## Binding cautions

- Sealed examination/probe files in this tree are read-only.
- `datasets/private/`, `datasets/raw/`, `datasets/cache/` are git-ignored on purpose (see `.gitignore`).
- The frozen 4096-token tokenizer is never refit by anything in this tree.
